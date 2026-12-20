/**
 * @file include/Core/Algorithms/Solver/BiCgStab.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行 BiCGStab 的数值递推及终止检查。
 *
 * @details
 * 算法借用矩阵原语、预条件动作和预分配向量，以两阶段方向校正更新解。候选收敛、刷新和最终报告使用真实残差，异常由所借运算按各自契约传播。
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
     * @struct emberfield::algorithms::BiCgStabWorkspace
     * @brief 将右预条件迭代所需的十个向量借给算法。
     *
     * @details 右端与初值必须在调用前就绪。八个工作向量在递推中分别保存残差、影子残差、
     * 两个阶段的方向及其乘积。预条件输出须和输入独立，因为递推仍使用未预条件的方向。
     * 所有向量长度等于矩阵阶数，使用同一设备上的独立全局存储。工作区按值传递引用，
     * 调用方持有实际缓冲区，可在同一实例上顺序复用。
     *
     * @tparam T 与向量及执行原语一致的实数精度。
     *
     * @par 使用示例
     * 各向量已分配，operations 与 precondition 已针对同一矩阵准备。
     * @code{.cpp}
     * BiCgStabWorkspace<double> work{rhs, x, residual, shadow, p, v, s, t, preconditionedP, preconditionedS};
     * const auto report = biCgStab(200, 1e-8, 0.0, 25, operations, precondition, work, observer);
     * if (report.status_ == SolveStatus::Converged) {
     *     // x 中保存通过真实残差检查的解。
     * }
     * @endcode
     *
     * @see emberfield::algorithms::biCgStab
     */
    template <linalg::Scalar T>
    struct BiCgStabWorkspace {
        const Vector<T>& rhs_; //!< 只读右端项 b。
        Vector<T>& x_; //!< 进入时的初值及原位更新的近似解。
        Vector<T>& r_; //!< 当前递推残差或重新计算的真实残差。
        Vector<T>& shadow_; //!< 当前递推周期固定的影子残差。
        Vector<T>& p_; //!< 第一阶段未预条件的搜索方向。
        Vector<T>& v_; //!< 矩阵与预条件后搜索方向的乘积。
        Vector<T>& s_; //!< 第一阶段步长更新后的中间残差。
        Vector<T>& t_; //!< 矩阵与预条件后中间残差的乘积。
        Vector<T>& preconditionedP_; //!< 第一阶段右预条件搜索方向。
        Vector<T>& preconditionedS_; //!< 第二阶段右预条件中间残差。
    };

    /*!
     * @brief 在借用的工作区上执行右预条件 BiCGStab 并复核最终残差。
     *
     * @details 用初值计算 r=b-Ax、右端二范数和阈值 max(atol,rtol*||b||₂)。
     * 初值达标时返回零轮。开始递推前将真实残差保存为影子残差。
     *
     * @par 双阶段递推
     * 1. 计算 rho=shadow·r。首轮或重启后取 p=r，其余轮使用
     *    beta=(rho/rhoPrevious)*(alpha/omega)，令 p=r+beta*(p-omega*v)。
     * 2. 求 phat=M⁻¹p 和 v=A*phat，再用 alpha=rho/(shadow·v) 更新 x+=alpha*phat，
     *    同时构造 s=r-alpha*v。若 s 的范数已达标，立即检查真实残差，未达标则用它重启。
     * 3. 常规第二阶段求 shat=M⁻¹s 与 t=A*shat，令 omega=(t·s)/(t·t)。
     *    更新 x+=omega*shat 和 r=s-omega*t。物理解的两个增量均来自右预条件后的方向。
     *
     * @par 刷新、终止与成本
     * 递推残差达标或命中刷新周期时重算 b-Ax。继续迭代时，以该残差更新影子向量并重新建立方向。
     * 零 rho、零分母或零 omega 进入 Breakdown，非有限递推量进入 NonFinite。
     * 正常返回前再次计算真实残差，最终达标时报告 Converged，最终范数非有限时报告 NonFinite。
     * 轮内中断计入当前尝试轮。观察回调区分初始、逐轮与最终事件，逐轮事件标明残差来源。
     * 普通一轮最多两次 SpMV、两次预条件和若干全长向量操作。
     *
     * @tparam T 向量的实数精度。
     * @tparam Operations 满足 KrylovOperations 的运算类型。
     * @tparam Precondition 满足 PreconditionAction 的固定线性右预条件动作。
     * @tparam Observer 满足 IterationSink 的回调类型。
     * @param[in] maxIterations 非负的迭代预算，零表示只检查初值。
     * @param[in] relativeTolerance 有限且处于 [0, 1) 的相对容差，乘以右端二范数参与停止判断。
     * @param[in] absoluteTolerance 有限非负的绝对容差，与残差二范数同量纲。
     * @param[in] residualRefreshInterval 正的真实残差刷新周期，单位为迭代轮。
     * @param[in,out] operations 已绑定系数矩阵的执行资源。
     * @param[in,out] precondition 已准备的同源右预条件动作。
     * @param[in,out] s 包含输入右端、原地解及八个工作向量的借用视图。
     * @param[in,out] observe 同步无异常观察回调。
     * @pre 调用方已按上述范围校验迭代参数。
     * @pre 向量等长、同设备、使用全局存储且互不重叠。调用方保证预条件动作满足递推要求。
     * @return 终止状态、迭代计数和最终真实残差。零右端时相对残差字段取绝对残差。
     * @note 借用运算抛出的异常向上传播，近似解或工作向量可能已局部更新。
     * @see emberfield::algorithms::BiCgStabWorkspace
     */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> biCgStab(int maxIterations, T relativeTolerance, T absoluteTolerance, int residualRefreshInterval,
                            Operations& operations, Precondition& precondition, BiCgStabWorkspace<T> s,
                            Observer& observe) {
        const auto finish = [&](SolveStatus status, int iterations, T normB, T tolerance) -> SolveResult<T> {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BiCgStab::finish", emberfield::NvtxColor::Magenta);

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

        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BiCgStab::solve", emberfield::NvtxColor::Magenta);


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
        operations.copy(s.r_, s.shadow_);
        T rhoPrevious = 1, alpha = 1, omega = 1;
        bool fresh = true;
        for (int k = 0; k < maxIterations; ++k) {
            EMBERFIELD_NVTX_SCOPE("emberfield::BiCgStab::iteration");
            const int iterations = k + 1;
            const T rho = operations.dot(s.shadow_, s.r_);
            if (!std::isfinite(rho)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (rho == 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            if (fresh) {
                operations.copy(s.r_, s.p_);
                fresh = false;
            }
            else {
                const T beta = (rho / rhoPrevious) * (alpha / omega);
                if (!std::isfinite(beta)) {
                    return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
                }
                operations.axpy(-omega, s.v_, s.p_);
                operations.scale(beta, s.p_);
                operations.axpy(T(1), s.r_, s.p_);
            }
            precondition.apply(s.p_, s.preconditionedP_);
            operations.multiply(s.preconditionedP_, s.v_);
            const T denominator = operations.dot(s.shadow_, s.v_);
            if (!std::isfinite(denominator)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (denominator == 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            alpha = rho / denominator;
            if (!std::isfinite(alpha)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            operations.copy(s.r_, s.s_);
            operations.axpy(-alpha, s.v_, s.s_);
            operations.axpy(alpha, s.preconditionedP_, s.x_);
            const T normS = operations.norm(s.s_);
            if (!std::isfinite(normS)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (normS <= tolerance) {
                EMBERFIELD_NVTX_SCOPE("emberfield::BiCgStab::earlyResidualCheck");
                operations.residual(s.rhs_, s.x_, s.r_);
                residual = operations.norm(s.r_);
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
                if (residual <= tolerance || !std::isfinite(residual)) {
                    return finish(SolveStatus::MaxIterations, iterations, normB, tolerance);
                }
                operations.copy(s.r_, s.shadow_);
                fresh = true;
                continue;
            }
            precondition.apply(s.s_, s.preconditionedS_);
            operations.multiply(s.preconditionedS_, s.t_);
            const T tt = operations.dot(s.t_, s.t_), ts = operations.dot(s.t_, s.s_);
            if (!std::isfinite(tt) || !std::isfinite(ts)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (tt == 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            omega = ts / tt;
            if (!std::isfinite(omega)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (omega == 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            operations.axpy(omega, s.preconditionedS_, s.x_);
            operations.copy(s.s_, s.r_);
            operations.axpy(-omega, s.t_, s.r_);
            residual = operations.norm(s.r_);
            if (!std::isfinite(residual)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            const bool refreshed = residual <= tolerance || iterations % residualRefreshInterval == 0;
            if (refreshed) {
                EMBERFIELD_NVTX_SCOPE("emberfield::BiCgStab::residualRefresh");
                operations.residual(s.rhs_, s.x_, s.r_);
                residual = operations.norm(s.r_);
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
                if (residual <= tolerance || !std::isfinite(residual)) {
                    return finish(SolveStatus::MaxIterations, iterations, normB, tolerance);
                }
                operations.copy(s.r_, s.shadow_);
                fresh = true;
            }
            if (!refreshed) {
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::Recursive, {}});
            }
            rhoPrevious = rho;
        }
        return finish(SolveStatus::MaxIterations, maxIterations, normB, tolerance);
    }
} // namespace emberfield::algorithms
