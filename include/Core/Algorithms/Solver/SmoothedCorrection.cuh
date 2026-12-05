/**
 * @file include/Core/Algorithms/Solver/SmoothedCorrection.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组合单层预条件校正与可选前后平滑。
 *
 * @details 算法借用矩阵运算、已有平滑器和可写工作向量。矩阵计划及各动作的状态由调用方管理。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <functional>
#include <utility>

namespace emberfield::algorithms {
    /*!
     * @brief 从给定右端生成经过前后平滑的单层校正。
     *
     * @details 前平滑从零开始，随后将原预条件动作作用于剩余残差，并累加返回的增量。
     * 前平滑缺省时直接将原动作作用于原右端。后平滑使用原右端和已有校正继续更新。
     * 每次阶段调用接续上一次返回的近似解，次数独立于平滑器内部的扫掠次数。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam Ops 借用的矩阵与向量运算。
     * @tparam Smooth 以传入的近似解为初值并更新它的平滑器类型。
     * @tparam Correct 以只读右端和可写输出调用的预条件动作。
     * @param[in,out] ops 绑定同一矩阵的运算。
     * @param[in,out] pre 前平滑器，可为空。
     * @param[in] preApplications 前平滑器的调用次数。
     * @param[in,out] post 后平滑器，可为空。
     * @param[in] postApplications 后平滑器的调用次数。
     * @param[in,out] correct 原预条件动作。
     * @param[in] rhs 原右端。
     * @param[out] x 校正量。
     * @param[out] residual 前平滑后的残差暂存。
     * @param[out] delta 原动作的增量暂存。
     * @pre 非空阶段已准备，对应次数为正。向量等长、同设备、互不别名。
     * @note 借用操作抛出的异常直接传播，工作向量可能已部分更新。
     */
    template <linalg::Scalar T, KrylovOperations<T> Ops, PreconditionAction<T> Smooth, class Correct>
        requires std::invocable<Correct&, const Vector<T>&, Vector<T>&>
    void smoothedCorrection(Ops& ops, Smooth* pre, std::size_t preApplications, Smooth* post,
                            std::size_t postApplications, Correct& correct, const Vector<T>& rhs, Vector<T>& x,
                            Vector<T>& residual, Vector<T>& delta) {
        if (pre) {
            ops.clear(x);
            for (std::size_t i = 0; i < preApplications; ++i) {
                pre->apply(rhs, x);
            }
            ops.residual(rhs, x, residual);
            std::invoke(correct, std::as_const(residual), delta);
            ops.axpy(T(1), delta, x);
        }
        else {
            std::invoke(correct, rhs, x);
        }
        if (post) {
            for (std::size_t i = 0; i < postApplications; ++i) {
                post->apply(rhs, x);
            }
        }
    }
} // namespace emberfield::algorithms
