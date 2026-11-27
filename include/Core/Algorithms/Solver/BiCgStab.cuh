/**
 * @file include/Core/Algorithms/Solver/BiCgStab.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用输入、执行接口与工作区的BiCgStab递推。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Solver/Options.cuh>
#include <algorithm>
#include <cmath>
/**
 * @brief 不拥有执行资源的领域算法。 */
namespace emberfield::algorithms {
    /**
     * @struct emberfield::algorithms::BiCgStabWorkspace
     * @brief 具名借用工作区，所有向量等长且互不重叠。
     * @tparam T 受支持实数。
     * @code
     * BiCgStabWorkspace<double> work{b,x,r,shadow,p,v,s,t,phat,shat};
     * @endcode
     */
    template <linalg::Scalar T>
    struct BiCgStabWorkspace {
        const Vector<T>& rhs_; //!< 借用rhs向量，不拥有存储。
        Vector<T>& x_; //!< 借用x向量，不拥有存储。
        Vector<T>& r_; //!< 借用r向量，不拥有存储。
        Vector<T>& shadow_; //!< 借用shadow向量，不拥有存储。
        Vector<T>& p_; //!< 借用p向量，不拥有存储。
        Vector<T>& v_; //!< 借用v向量，不拥有存储。
        Vector<T>& s_; //!< 借用s向量，不拥有存储。
        Vector<T>& t_; //!< 借用t向量，不拥有存储。
        Vector<T>& preconditionedP_; //!< 借用preconditionedP向量，不拥有存储。
        Vector<T>& preconditionedS_; //!< 借用preconditionedS向量，不拥有存储。
    };
    /*!
     * @brief 在调用方提供的存储上执行BiCgStab，最终重新验证真实残差。
     * @tparam T 实数。
     * @tparam Operations 满足KrylovOperations的借用执行接口。
     * @tparam Precondition 固定线性预条件动作；CG另要求对称正定。
     * @tparam Observer 无异常标量观察回调。
     * @param[in] options 有效容差/迭代/刷新配置。
     * @param[in] operations 已绑定矩阵的执行接口。
     * @param[in,out] precondition 已准备的预条件动作。
     * @param[in] s 输入rhs、原地解x及可写工作区。
     * @param[in] observe 同步观察回调，不保留引用、不重入。
     * @pre 同设备global、形状匹配，无交叠，资源覆盖调用；数学前提由调用方保证。
     * @return 数值终止及真实残差；异常时工作区允许部分改变，不分配工作向量。
     * @code
     * auto report = biCgStab(options,operations,precondition,work,observe);
     * @endcode
     */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> biCgStab(const BiCgStabOptions<T>& options, Operations& operations, Precondition& precondition,
                            BiCgStabWorkspace<T> s, Observer& observe) {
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
        const T tolerance = std::max(options.absoluteTolerance_, options.relativeTolerance_ * normB);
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
        for (int k = 0; k < options.maxIterations_; ++k) {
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
            const bool refreshed = residual <= tolerance || iterations % options.residualRefreshInterval_ == 0;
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
        return finish(SolveStatus::MaxIterations, options.maxIterations_, normB, tolerance);
    }
} // namespace emberfield::algorithms
