/**
 * @file include/Core/Algorithms/Solver/Richardson.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行预条件 Richardson 迭代。
 *
 * @details
 * 在给定初值上反复使用预条件动作校正真实残差，按照绝对和相对容差及迭代预算结束。
 * 系数矩阵及两个工作向量由调用者提供，可在重复求解中复用。
 * 每次校正后的残差可通过观察回调传递给上层。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <algorithm>
#include <cmath>

namespace emberfield::algorithms {
    /*!
     * @brief 以固定松弛系数和逐轮真实残差执行预条件 Richardson。
     *
     * @details 先由输入初值计算 r=b-Ax，阈值取 max(atol,rtol*||b||₂)。
     * 只在右端范数及残差有限、残差超出阈值且预算仍有剩余时进入校正。
     * 每轮先取得 z=M⁻¹r，再原地执行 x+=omega*z，随后重算真实残差。
     *
     * @par 停止规则与结果
     * 初值达标或预算为零时没有校正。最终范数非有限时返回 NonFinite，
     * 否则根据真实残差返回 Converged 或 MaxIterations。初始、每轮及最终事件均为真实残差。
     * correction 只在至少执行过一次校正时保存最后一轮的校正，residual 是退出时的真实残差。
     * 对 n 阶、m 条目的矩阵，每轮除预条件成本外为 O(m+n)。收敛性取决于矩阵、预条件动作与权重。
     *
     * @tparam T 实数精度。
     * @tparam Operations 提供残差、范数与向量更新的借用类型。
     * @tparam Precondition 提供覆盖式校正的动作类型。
     * @tparam Notify 同步无异常的观察回调类型。
     * @param[in] maxIterations 非负的迭代预算，零表示只检查初值。
     * @param[in] relativeTolerance 有限且处于 [0, 1) 的相对容差，乘以右端二范数参与停止判断。
     * @param[in] absoluteTolerance 有限非负的绝对容差，与残差二范数同量纲。
     * @param[in] omega 有限正的外层校正权重。
     * @param[in,out] ops 绑定系数矩阵的运算对象。
     * @param[in,out] precondition 已按同一矩阵准备的预条件动作。
     * @param[in] rhs 只读右端。
     * @param[in,out] x 初值与当前解。
     * @param[out] residual 真实残差向量。
     * @param[out] correction 预条件校正工作向量。
     * @param[in,out] notify 接收迭代快照的观察回调。
     * @pre 调用方已按上述范围校验迭代参数。
     * @pre 所有向量等长、同设备且各自存储独立，满足借用运算的存储要求。
     * @return 终态、实际完成的校正次数与真实残差。零右端时相对残差字段使用绝对残差。
     * @note 借用操作异常传播，解和缓存可能已经修改。
     *
     * @code{.cpp}
     * // 向量和预条件动作已针对同一系统准备，x 保存初值。
     * auto observe = [](const IterationInfo<double>&) noexcept {};
     * const auto report =
     *     richardson(200, 1e-8, 0.0, 0.8, operations, precondition, rhs, x, residual, correction, observe);
     * if (report.status_ == SolveStatus::Converged) {
     *     // 消费当前近似解。
     * }
     * @endcode
     */
    template <linalg::Scalar T, KrylovOperations<T> Operations, PreconditionAction<T> Precondition,
              IterationSink<T> Notify>
    SolveResult<T> richardson(int maxIterations, T relativeTolerance, T absoluteTolerance, T omega, Operations& ops,
                              Precondition& precondition, const Vector<T>& rhs, Vector<T>& x, Vector<T>& residual,
                              Vector<T>& correction, Notify& notify) {
        const T normB = ops.norm(rhs);
        const T tolerance = std::max(absoluteTolerance, relativeTolerance * normB);
        ops.residual(rhs, x, residual);
        T norm = ops.norm(residual);
        notify({0, norm, tolerance, IterationKind::Initial, ResidualKind::True, {}});

        int iterations = 0;
        while (std::isfinite(normB) && std::isfinite(norm) && norm > tolerance && iterations < maxIterations) {
            precondition.apply(residual, correction);
            ops.axpy(omega, correction, x);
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
