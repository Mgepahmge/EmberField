/** @file Cg.cuh @brief 借用输入、执行接口与工作区的Cg递推。 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Solver/Options.cuh>
#include <algorithm>
#include <cmath>
/** @brief 不拥有执行资源的领域算法。 */
namespace emberfield::algorithms {
    /** @brief 具名借用工作区，所有向量等长且互不重叠。
     * @tparam T 受支持实数。@code CgWorkspace<double> work{b,x,r,z,p,product}; @endcode */
    template <linalg::Scalar T>
    struct CgWorkspace {
        const Vector<T>& rhs_; ///< 借用rhs向量，不拥有存储。
        Vector<T>& x_; ///< 借用x向量，不拥有存储。
        Vector<T>& r_; ///< 借用r向量，不拥有存储。
        Vector<T>& z_; ///< 借用z向量，不拥有存储。
        Vector<T>& p_; ///< 借用p向量，不拥有存储。
        Vector<T>& product_; ///< 借用product向量，不拥有存储。
    };
    /** @brief 在调用方提供的存储上执行Cg，最终重新验证真实残差。
     * @tparam T 实数。@tparam Operations 满足KrylovOperations的借用执行接口。
     * @tparam Precondition 固定线性预条件动作；CG另要求对称正定。
     * @tparam Observer 无异常标量观察回调。
     * @param options 有效容差/迭代/刷新配置。@param operations 已绑定矩阵的执行接口。
     * @param precondition 已准备的预条件动作。@param s 输入rhs、原地解x及可写工作区。
     * @param observe 同步观察回调，不保留引用、不重入。
     * @pre 同设备global、形状匹配，无交叠，资源覆盖调用；数学前提由调用方保证。
     * @return 数值终止及真实残差；异常时工作区允许部分改变，不分配工作向量。
     * @code auto report = cg(options,operations,precondition,work,observe); @endcode */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> cg(const CgOptions<T>& options, Operations& operations, Precondition& precondition, CgWorkspace<T> s,
                      Observer& observe) {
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
        T previousRho = 0;
        bool fresh = true;
        for (int k = 0; k < options.maxIterations_; ++k) {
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
            const bool refreshed = residual <= tolerance || iterations % options.residualRefreshInterval_ == 0;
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
        return finish(SolveStatus::MaxIterations, options.maxIterations_, normB, tolerance);
    }
} // namespace emberfield::algorithms
