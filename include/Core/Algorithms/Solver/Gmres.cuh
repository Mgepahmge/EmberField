/**
 * @file include/Core/Algorithms/Solver/Gmres.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行固定右预条件的重启 GMRES。
 *
 * @details gmres() 在调用方提供的设备向量上生成 Arnoldi 基，以两遍经典 Gram–Schmidt
 * 构造 Hessenberg 列，按重启周期计算解校正。基向量运算使用已有的矩阵向量乘、
 * 点积和向量更新原语，正交化系数、Givens 旋转和三角回代保存在借用的主机暂存中。
 *
 * 算法通过递推估计决定何时形成候选解，通过原系统的真实残差确认收敛。
 * 调用方负责准备并复用矩阵运算、右预条件状态与混合工作区。
 *
 * @see emberfield::algorithms::GmresWorkspace
 * @see emberfield::algorithms::gmres
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>

namespace emberfield::algorithms {
    /**
     * @struct emberfield::algorithms::GmresWorkspace
     * @brief 借用一次重启周期的设备向量及小型最小二乘工作区。
     *
     * @details 视图中的引用和 span 借用调用方的存储。对阶数为 n 的系统，rhs_ 和 x_ 在调用前
     * 分别保存原右端和初值。实际使用的设备向量均有 n 个元素、使用同一设备上的独立 Global 存储。
     * 算法保留 rhs_，在周期边界更新 x_ 和 residual_。正迭代预算下还需 combination_ 和 correction_，
     * 分别暂存原基的线性组合和一次预条件输出。
     *
     * @par 基容量和主机布局
     * 允许每周期执行 m 步时，basis_ 须借用 m + 1 个向量。第 j 步读取 basis_[0] 至 basis_[j]。
     * basis_[j + 1] 先保存 A B v_j，再在继续迭代时归一化为下一基向量，编号从零开始。
     * hessenberg_ 有 m(m + 1) 项，列距为 m + 1。消去次对角后，回代只读取已接受列的上三角部分。
     * cosine_、sine_、coefficients_ 各需 m 项，leastSquares_ 需 m + 1 项。
     * coefficients_ 先存一遍正交化的点积，周期结束后原地存入回代系数。
     *
     * @par 初始化与复用
     * 每个周期从当前真实残差重新初始化首个基向量和最小二乘右端首项。
     * 其余工作内容在读取前由算法写入，可复用之前的存储。零迭代预算只读取右端和解并写入真实残差。
     * 调用期间所有借用都须有效，持有者可以在返回后为下一右端顺序复用这些缓冲。
     *
     * @tparam T 设备向量及主机标量的实数精度，支持 float 和 double。
     *
     * @par 使用示例
     * 下例使用两步重启容量。operations 和 precondition 已绑定同一系统。
     * 右端、解、中间向量和三个基向量满足上述设备存储约束。
     * @code{.cpp}
     * #include <Core/Algorithms/Solver/Gmres.cuh>
     * #include <array>
     *
     * template <emberfield::algorithms::KrylovOperations<double> Operations,
     *           emberfield::algorithms::PreconditionAction<double> Precondition>
     * emberfield::SolveResult<double> solveWithGmresWorkspace(
     *     Operations& operations, Precondition& precondition, const emberfield::Vector<double>& rhs,
     *     emberfield::Vector<double>& x, emberfield::Vector<double>& residual,
     *     emberfield::Vector<double>& combination, emberfield::Vector<double>& correction,
     *     std::array<emberfield::Vector<double>, 3>& basis) {
     *     std::array<double, 6> hessenberg{};
     *     std::array<double, 2> cosine{}, sine{}, coefficients{};
     *     std::array<double, 3> leastSquares{};
     *     emberfield::algorithms::GmresWorkspace<double> work{
     *         rhs, x, residual, combination, correction, basis, hessenberg,
     *         cosine, sine, leastSquares, coefficients};
     *     auto observe = [](const emberfield::IterationInfo<double>&) noexcept {};
     *     return emberfield::algorithms::gmres(100, 1e-8, 0.0, operations, precondition, work, observe);
     * }
     * @endcode
     *
     * @see emberfield::algorithms::gmres
     */
    template <linalg::Scalar T>
    struct GmresWorkspace {
        const Vector<T>& rhs_; //!< 原系统右端项。
        Vector<T>& x_; //!< 初值及已提交的近似解。
        Vector<T>& residual_; //!< 重启和终止时计算的真实残差。
        Vector<T>& combination_; //!< 解更新所用的原基线性组合。
        Vector<T>& correction_; //!< 预条件输出，复用于 Arnoldi 和解更新。
        std::span<Vector<T>> basis_; //!< 各列为已分配的独立设备向量。
        std::span<T> hessenberg_; //!< 主机上的列主序 Hessenberg 矩阵。
        std::span<T> cosine_; //!< Givens 旋转余弦。
        std::span<T> sine_; //!< Givens 旋转正弦。
        std::span<T> leastSquares_; //!< 逐列旋转后的最小二乘右端。
        std::span<T> coefficients_; //!< 正交化投影及三角回代的复用暂存。
    };

    /*!
     * @brief 以重启 GMRES 最小化原系统残差并写回近似解。
     *
     * @details 初始残差为 r = b − Ax，停止阈值为 max(atol, rtol × ||b||₂)。
     * 初值达标或总预算为零时直接返回。每个周期以 r / ||r||₂ 开始，
     * 实际步数上限取工作区容量与剩余总预算的较小值。
     *
     * @par Arnoldi 扩展与最小二乘更新
     * 1. 对当前基向量应用右预条件，再以原矩阵乘预条件输出，得到 w = A B v_j。
     * 2. 以当前各列 v_i 为基执行两遍经典 Gram–Schmidt。每遍先计算一组点积，
     *    再扣除同一组投影，并更新本列的 Hessenberg 系数。两遍结束后的 ||w||₂ 是本列次对角量。
     * 3. 将此前的 Givens 旋转作用于本列，再用当前对角和次对角量建立新旋转。旋转后
     *    最小二乘右端的末端分量绝对值给出残差估计。若本周期继续，将 w 归一化为新基向量。
     * 4. 周期结束时，用已接受的上三角部分回代得到 y，将原基组合 Vy 交给 B，再更新 x。
     *    固定线性契约使 B(Vy) 等于预条件后各列的同系数组合。
     *
     * @par 重启与真实残差
     * 残差估计达到阈值、周期长度用尽或新方向相关时结束当前周期。若已有可用列，
     * 形成校正后重新计算 b − Ax，只有该范数达标才返回 Converged。估计达标而真实残差仍超限时，
     * 若仍可继续，则用真实残差重启。总预算用尽且超限时返回 MaxIterations。
     *
     * 方向相关阈值取机器精度乘以未正交化方向的范数。旋转后的新对角量低于或等于该阈值时，
     * 当前列不参加回代。次对角量低于或等于阈值但新对角有效时，当前列仍参与解更新。
     * 相关导致无法继续且真实残差超限时返回 Breakdown。遇到非有限递推量时可提前返回
     * NonFinite，报告对应已提交的近似解。一次已进入但中断的 Arnoldi 步仍计入总步数。
     *
     * @par 观察与代价
     * 初始和最终事件使用真实残差。周期内继续扩展时报告递推估计，周期结束时报告更新后的
     * 真实残差。每步使用一次预条件动作、一次 SpMV 以及随列数增长的点积和向量更新。
     * 形成周期校正需要额外的预条件应用和真实残差计算。算法复用工作区，在调用中无长期资源转移。
     *
     * @tparam T 向量和主机工作区的实数精度。
     * @tparam Operations 绑定原系统矩阵的 Krylov 运算类型。
     * @tparam Precondition 已针对原系统准备的固定线性预条件动作。
     * @tparam Observer 同步观察接口。
     * @param[in] maxIterations 总 Arnoldi 步数预算，零表示只检查初值。
     * @param[in] relativeTolerance 非负且小于 1 的有限相对容差。
     * @param[in] absoluteTolerance 非负且有限的绝对容差。
     * @param[in,out] operations 借用的矩阵和向量运算。
     * @param[in,out] precondition 借用的右预条件动作。
     * @param[in,out] s 借用的输入、原位解、设备工作向量及主机小系统暂存。
     * @param[in,out] observe 同步的无异常回调，报告初始、迭代及终止事件。
     * @pre 调用方已校验参数范围。有正迭代预算时，basis_.size() - 1 在正 int 范围内，
     * 主机缓冲容量符合 GmresWorkspace 的布局要求。
     * @pre 实际使用的设备向量与矩阵契合，等阶、同设备、使用 Global 存储且互不重叠。
     * 预条件动作与矩阵同源且固定线性。调用期间不得并发改写借用资源。
     * @return 终止状态、尝试步数和最终真实残差。零右端时相对残差字段使用绝对残差。
     * @note 借用运算或预条件动作抛出的异常直接传播，工作区可能已经部分更新。
     * @see emberfield::algorithms::GmresWorkspace
     */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> gmres(int maxIterations, T relativeTolerance, T absoluteTolerance, Operations& operations,
                         Precondition& precondition, GmresWorkspace<T> s, Observer& observe) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Gmres::solve", emberfield::NvtxColor::Magenta);
        const T normB = operations.norm(s.rhs_);
        const T tolerance = std::max(absoluteTolerance, relativeTolerance * normB);
        const auto trueResidual = [&] {
            operations.residual(s.rhs_, s.x_, s.residual_);
            return operations.norm(s.residual_);
        };
        T residual = trueResidual();
        int iterations = 0;
        const auto finish = [&](SolveStatus status) -> SolveResult<T> {
            if (!std::isfinite(normB) || !std::isfinite(residual)) {
                status = SolveStatus::NonFinite;
            }
            else if (residual <= tolerance) {
                status = SolveStatus::Converged;
            }
            observe({iterations, residual, tolerance, IterationKind::Final, ResidualKind::True, status});
            return {status, iterations, residual, normB > 0 ? residual / normB : residual};
        };
        const auto normalize = [&](Vector<T>& v, T norm) {
            // 先提升次正规范数的量级，避免直接取倒数时溢出。
            const T divisor = std::max(norm, std::numeric_limits<T>::min());
            operations.scale(T(1) / divisor, v);
            if (norm < divisor) {
                operations.scale(divisor / norm, v);
            }
        };
        observe({0, residual, tolerance, IterationKind::Initial, ResidualKind::True, {}});
        if (!std::isfinite(normB) || !std::isfinite(residual) || residual <= tolerance || maxIterations == 0) {
            return finish(SolveStatus::MaxIterations);
        }

        const auto stride = s.basis_.size();
        const int restart = static_cast<int>(stride - 1);
        const auto column = [&](int j) { return s.hessenberg_.subspan(static_cast<std::size_t>(j) * stride, stride); };
        while (iterations < maxIterations) {
            operations.copy(s.residual_, s.basis_[0]);
            normalize(s.basis_[0], residual);
            s.leastSquares_[0] = residual;
            int columns = 0;
            bool dependent = false;
            const int cycleLength = std::min(restart, maxIterations - iterations);
            for (int j = 0; j < cycleLength; ++j) {
                ++iterations;
                auto& w = s.basis_[j + 1];
                precondition.apply(s.basis_[j], s.correction_);
                operations.multiply(s.correction_, w);
                const T originalNorm = operations.norm(w);
                if (!std::isfinite(originalNorm)) {
                    return finish(SolveStatus::NonFinite);
                }
                auto h = column(j);
                std::fill_n(h.begin(), j + 1, T(0));
                for (int pass = 0; pass < 2; ++pass) {
                    for (int i = 0; i <= j; ++i) {
                        s.coefficients_[i] = operations.dot(s.basis_[i], w);
                    }
                    for (int i = 0; i <= j; ++i) {
                        h[i] += s.coefficients_[i];
                        operations.axpy(-s.coefficients_[i], s.basis_[i], w);
                    }
                }
                const T nextNorm = operations.norm(w);
                if (!std::isfinite(nextNorm)) {
                    return finish(SolveStatus::NonFinite);
                }
                for (int i = 0; i < j; ++i) {
                    const T rotated = s.cosine_[i] * h[i] + s.sine_[i] * h[i + 1];
                    h[i + 1] = -s.sine_[i] * h[i] + s.cosine_[i] * h[i + 1];
                    h[i] = rotated;
                }
                const T diagonal = std::hypot(h[j], nextNorm);
                if (!std::isfinite(diagonal)) {
                    return finish(SolveStatus::NonFinite);
                }
                const T rankTolerance = std::numeric_limits<T>::epsilon() * originalNorm;
                if (diagonal <= rankTolerance) {
                    dependent = true;
                    break;
                }
                s.cosine_[j] = h[j] / diagonal;
                s.sine_[j] = nextNorm / diagonal;
                h[j] = diagonal;
                s.leastSquares_[j + 1] = -s.sine_[j] * s.leastSquares_[j];
                s.leastSquares_[j] *= s.cosine_[j];
                ++columns;
                dependent = nextNorm <= rankTolerance;
                const T estimate = std::abs(s.leastSquares_[j + 1]);
                if (dependent || estimate <= tolerance || columns == cycleLength) {
                    break;
                }
                observe({iterations, estimate, tolerance, IterationKind::Iteration, ResidualKind::Recursive, {}});
                normalize(w, nextNorm);
            }

            if (columns != 0) {
                for (int i = columns - 1; i >= 0; --i) {
                    T value = s.leastSquares_[i];
                    for (int j = i + 1; j < columns; ++j) {
                        value -= column(j)[i] * s.coefficients_[j];
                    }
                    s.coefficients_[i] = value / column(i)[i];
                    if (!std::isfinite(s.coefficients_[i])) {
                        return finish(SolveStatus::NonFinite);
                    }
                }
                operations.copy(s.basis_[0], s.combination_);
                operations.scale(s.coefficients_[0], s.combination_);
                for (int i = 1; i < columns; ++i) {
                    operations.axpy(s.coefficients_[i], s.basis_[i], s.combination_);
                }
                precondition.apply(s.combination_, s.correction_);
                if (!std::isfinite(operations.norm(s.correction_))) {
                    return finish(SolveStatus::NonFinite);
                }
                operations.axpy(T(1), s.correction_, s.x_);
                residual = trueResidual();
            }
            observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
            if (dependent || residual <= tolerance || !std::isfinite(residual)) {
                return finish(dependent ? SolveStatus::Breakdown : SolveStatus::MaxIterations);
            }
        }
        return finish(SolveStatus::MaxIterations);
    }
} // namespace emberfield::algorithms
