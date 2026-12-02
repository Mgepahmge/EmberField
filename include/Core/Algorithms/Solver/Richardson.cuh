/**
 * @file include/Core/Algorithms/Solver/Richardson.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行预条件 Richardson 迭代。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Solver/Options.cuh>
#include <algorithm>
#include <cmath>

namespace emberfield::algorithms {
    /*!
     * @brief 从给定初值迭代，以真实残差判断收敛。
     * @details 每轮用预条件子把残差映射为校正量，再按外层权重更新解。每次检查使用更新后
     * 的真实残差。返回收敛、迭代预算用尽或非有限状态。调用者提供全部工作向量。
     * @tparam T 实数类型。
     * @tparam Operations 提供迭代向量运算的借用对象类型。
     * @tparam Precondition 提供近似逆动作的类型。
     * @tparam Notify 无异常的观察回调类型。
     * @param[in] options 已校验的迭代预算、容差和外层权重。
     * @param[in,out] ops 绑定系数矩阵的执行视图。
     * @param[in,out] precondition 与系数矩阵同源的预条件动作。
     * @param[in] rhs 右端项。
     * @param[in,out] x 初值和迭代解。
     * @param[out] residual 完整残差的工作向量。
     * @param[out] correction 预条件校正工作向量。
     * @param[in,out] notify 迭代事件回调。
     * @return 终止状态及最后一次残差检查值。
     * @pre 所有向量等长、同设备，各个可写向量不相互别名且不与右端项别名。
     */
    template <linalg::Scalar T, KrylovOperations<T> Operations, PreconditionAction<T> Precondition,
              IterationSink<T> Notify>
    SolveResult<T> richardson(const RichardsonSolverOptions<T>& options, Operations& ops, Precondition& precondition,
                              const Vector<T>& rhs, Vector<T>& x, Vector<T>& residual, Vector<T>& correction,
                              Notify& notify) {
        const T normB = ops.norm(rhs);
        const T tolerance = std::max(options.absoluteTolerance_, options.relativeTolerance_ * normB);
        ops.residual(rhs, x, residual);
        T norm = ops.norm(residual);
        notify({0, norm, tolerance, IterationKind::Initial, ResidualKind::True, {}});

        int iterations = 0;
        while (std::isfinite(normB) && std::isfinite(norm) && norm > tolerance && iterations < options.maxIterations_) {
            precondition.apply(residual, correction);
            ops.axpy(options.omega_, correction, x);
            ops.residual(rhs, x, residual);
            norm = ops.norm(residual);
            ++iterations;
            notify({iterations, norm, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
        }

        auto status = SolveStatus::MaxIterations;
        if (!std::isfinite(normB) || !std::isfinite(norm)) {
            status = SolveStatus::NonFinite;
        }
        else if (norm <= tolerance) {
            status = SolveStatus::Converged;
        }
        notify({iterations, norm, tolerance, IterationKind::Final, ResidualKind::True, status});
        return {status, iterations, norm, normB > 0 ? norm / normB : norm};
    }
} // namespace emberfield::algorithms
