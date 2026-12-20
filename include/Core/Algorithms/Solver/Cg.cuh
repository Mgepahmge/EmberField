/**
 * @file include/Core/Algorithms/Solver/Cg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 对借用的线性代数资源执行预条件 CG。
 *
 * @details
 * 算法显式更新残差、预条件残差、方向及矩阵乘积，并在候选收敛及配置周期校核真实残差。退出时填写一致的最终报告，迭代向量由调用者持有。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>

/**
 * @namespace emberfield::algorithms
 * @brief 组织借用计算原语和工作区的领域算法。
 */
namespace emberfield::algorithms {
    /**
     * @struct emberfield::algorithms::CgWorkspace
     * @brief 将 CG 的右端项、原地解和四个临时向量作为一个整体借给算法。
     *
     * @details Backend 创建并持有向量。CgWorkspace 只保存引用，
     * 可按值传给 cg。调用方负责保证所有向量在求解完成前有效。
     *
     * @par 数据布局与别名
     * 每个向量都是长度等于系数矩阵行数的设备全局存储向量，
     * 位于运算接口绑定矩阵的同一设备。各向量的存储互不重叠。
     * 例如 r 与 product 必须独立，因为残差更新要同时读取旧残差和矩阵乘积。
     * Backend 的 Pcg::apply 允许外部右端项与解别名，是因为它们先进入两个独立的
     * 内部向量，传到这一层时已满足互不重叠的约束。
     *
     * @par 读写顺序
     * rhs 在调用期间只读。x 进入算法时必须装有初值，退出时保存当前近似解。
     * 算法先把真实残差写入 r，应用预条件得到 z，再以 z 构造或更新 p。
     * product 保存 A*p，供步长计算和递推残差更新使用。
     * 每次调用都会根据本次输入初始化需要的中间量，同一组缓冲区可顺序服务多次求解。
     *
     * @par 退出后的状态
     * 正常退出前，算法会把重新计算的真实残差写入 r。
     * z、p 和 product 是过程数据，在初值收敛等提前退出的路径上可能尚未写入。
     * 若运算接口或预条件动作抛出异常，可写向量可能已被部分更新。
     *
     * @tparam T 与运算接口和所有向量一致的实数标量类型。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * // operations 已绑定矩阵，precondition 已准备，observe 为无异常观察回调。
     * // 以下六个设备向量已经分配在同一设备，且各自使用不同的存储。
     * emberfield::algorithms::CgWorkspace<double> work{rhs, x, r, z, p, product};
     * const auto result = emberfield::algorithms::cg(200, 1e-8, 0.0, 25, operations, precondition, work, observe);
     * @endcode
     *
     * @see emberfield::algorithms::cg
     */
    template <linalg::Scalar T>
    struct CgWorkspace {
        const Vector<T>& rhs_; //!< 本次迭代的只读右端。
        Vector<T>& x_; //!< 输入初值及原地更新的解。
        Vector<T>& r_; //!< 递推残差或重新计算的真实残差。
        Vector<T>& z_; //!< 预条件残差。
        Vector<T>& p_; //!< 当前搜索方向。
        Vector<T>& product_; //!< 矩阵作用于搜索方向的乘积。
    };

    /*!
     * @brief 在借用的向量上执行预条件共轭梯度迭代。
     *
     * @details 首先计算右端二范数和真实残差 r=b-Ax，以 max(atol,rtol*||b||₂) 为停止阈值。
     * 初值达标时直接返回零步。预算为零时仍进行初始和最终残差检查。
     *
     * @par 方向与步长
     * 每轮应用预条件得到 z，计算 rho=r·z。rho 必须有限且为正。
     * 首轮或重启后令 p=z，否则令 beta=rho/previousRho 并更新 p=z+beta*p。
     * 计算 q=A*p，检查曲率 p·q 为有限正值，再取 alpha=rho/(p·q)。
     * 原位更新 x+=alpha*p 和 r-=alpha*q。此递推要求 A 和固定线性预条件动作均对称正定。
     *
     * @par 残差刷新与终止
     * 递推残差达标或步数命中刷新周期时重算 b-Ax。仍需继续时标记 fresh，
     * 下一轮重新以 z 建立方向。非正内积或曲率进入 Breakdown，非有限标量进入 NonFinite。
     * 任何正常返回路径均重算真实残差。最终有限且达标时以 Converged 为准，
     * 非有限时以 NonFinite 为准，否则保留预算耗尽或递推中断状态。
     * 观察事件区分真实残差和递推残差。循环内异常终止的计数包含当前尝试轮次。
     *
     * @par 资源与计算开销
     * 设 n 为矩阵阶数，m 为 CSR 条目数。普通轮除预条件成本外为 O(m+n)，
     * 另有刷新和最终检查所需的 SpMV。调用方保持六个全长向量独立，重复求解可复用存储。
     *
     * @tparam T 实数精度。
     * @tparam Operations 满足 KrylovOperations 的运算类型。
     * @tparam Precondition 满足 PreconditionAction 的固定线性对称正定动作。
     * @tparam Observer 满足 IterationSink 的观察回调。
     * @param[in] maxIterations 非负的迭代预算，零表示只检查初值。
     * @param[in] relativeTolerance 有限且处于 [0, 1) 的相对容差，乘以右端二范数参与停止判断。
     * @param[in] absoluteTolerance 有限非负的绝对容差，与残差二范数同量纲。
     * @param[in] residualRefreshInterval 正的真实残差刷新周期，单位为迭代轮。
     * @param[in,out] operations 已绑定同一矩阵的运算资源。
     * @param[in,out] precondition 已准备的预条件动作。
     * @param[in,out] s 只读右端、原地解与四个可写工作向量。
     * @param[in,out] observe 同步无异常回调。
     * @pre 调用方已按上述范围校验迭代参数。
     * @pre 矩阵及预条件动作满足数学契约，向量等长、同设备、全局存储且互不重叠。
     * @return 最终状态、迭代计数和真实残差。零右端时相对残差字段取绝对残差。
     * @note 运算异常传播，可写向量可能已部分更新。
     *
     * @code{.cpp}
     * const auto report = cg(200, 1e-8, 0.0, 25, operations, precondition, work, observe);
     * if (report.status_ == SolveStatus::Converged) {
     *     // work.x_ 保存满足阈值的近似解。
     * }
     * @endcode
     * @see emberfield::algorithms::CgWorkspace
     */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> cg(int maxIterations, T relativeTolerance, T absoluteTolerance, int residualRefreshInterval,
                      Operations& operations, Precondition& precondition, CgWorkspace<T> s, Observer& observe) {
        const auto finish = [&](SolveStatus status, int iterations, T normB, T tolerance) -> SolveResult<T> {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::finish", emberfield::NvtxColor::Magenta);

            operations.residual(s.rhs_, s.x_, s.r_);
            const T residual = operations.norm(s.r_);
            if (!std::isfinite(residual) || !std::isfinite(normB)) {
                status = SolveStatus::NonFinite;
            }
            else if (residual <= tolerance) {
                status = SolveStatus::Converged;
            }
            else if (status == SolveStatus::Converged) {
                status = SolveStatus::MaxIterations;
            }
            observe({iterations, residual, tolerance, IterationKind::Final, ResidualKind::True, status});
            return {status, iterations, residual, normB > 0 ? residual / normB : residual};
        };

        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::solve", emberfield::NvtxColor::Magenta);


        const T normB = operations.norm(s.rhs_);
        const T tolerance = std::max(absoluteTolerance, relativeTolerance * normB);
        operations.residual(s.rhs_, s.x_, s.r_);
        T residual = operations.norm(s.r_);
        observe({0, residual, tolerance, IterationKind::Initial, ResidualKind::True, {}});
        if (!std::isfinite(normB) || !std::isfinite(residual)) {
            return finish(SolveStatus::NonFinite, 0, normB, tolerance);
        }
        if (residual <= tolerance) {
            return finish(SolveStatus::Converged, 0, normB, tolerance);
        }
        T previousRho = 0;
        bool fresh = true;
        for (int k = 0; k < maxIterations; ++k) {
            EMBERFIELD_NVTX_SCOPE("emberfield::Cg::iteration");
            const int iterations = k + 1;
            precondition.apply(s.r_, s.z_);
            const T rho = operations.dot(s.r_, s.z_);
            if (!std::isfinite(rho)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (rho <= 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            if (fresh) {
                operations.copy(s.z_, s.p_);
                fresh = false;
            }
            else {
                const T beta = rho / previousRho;
                if (!std::isfinite(beta)) {
                    return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
                }
                operations.scale(beta, s.p_);
                operations.axpy(T(1), s.z_, s.p_);
            }
            operations.multiply(s.p_, s.product_);
            const T curvature = operations.dot(s.p_, s.product_);
            if (!std::isfinite(curvature)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (curvature <= 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            const T alpha = rho / curvature;
            if (!std::isfinite(alpha)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            operations.axpy(alpha, s.p_, s.x_);
            operations.axpy(-alpha, s.product_, s.r_);
            residual = operations.norm(s.r_);
            if (!std::isfinite(residual)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            const bool refreshed = residual <= tolerance || iterations % residualRefreshInterval == 0;
            if (refreshed) {
                EMBERFIELD_NVTX_SCOPE("emberfield::Cg::residualRefresh");
                operations.residual(s.rhs_, s.x_, s.r_);
                residual = operations.norm(s.r_);
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
                if (!std::isfinite(residual) || residual <= tolerance) {
                    return finish(SolveStatus::MaxIterations, iterations, normB, tolerance);
                }
                fresh = true;
            }
            if (!refreshed) {
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::Recursive, {}});
            }
            previousRho = rho;
        }
        return finish(SolveStatus::MaxIterations, maxIterations, normB, tolerance);
    }
} // namespace emberfield::algorithms
