/**
 * @file include/Core/Algorithms/Solver/BlockRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行固定次数的分块残差校正。
 *
 * @details
 * 从给定初值求全局残差，借用局部近似逆得到校正，再按阻尼更新近似解。资源和停止策略由调用方管理，可在各多重网格层顺序复用。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>

namespace emberfield::algorithms {
    /*!
     * @brief 在给定初值上执行固定次数的分块残差校正。
     *
     * @details
     * 每轮先计算 r=b-Ax，再借用局部近似逆求 c，最后按 x←x+ωc
     * 原位校正。局部动作只消费该轮的全局残差；下一轮重新计算残差， 因此完整矩阵中的块外耦合通过外部残差进入迭代。
     *
     * 算法对扫描轮数不做收敛判断，零轮原样返回初值。每轮包括一次全局残差计算、一次局部动作和一次向量更新。所有设备资源均来自调用方，
     * 各阶段抛出异常时中间数据可能已更新。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @tparam Operations 提供该算法所需原位运算的借用对象类型。
     * @tparam Local 具有 apply 操作的局部求解动作类型。
     * @param[in] sweeps 执行的扫描次数。
     * @param[in] damping 外层校正的权重。
     * @param[in,out] operations 已绑定完整系数矩阵的残差和 AXPY 原语。
     * @param[in,out] local 已按同一矩阵准备的局部动作。
     * @param[in] rhs 同设备的只读右端项。
     * @param[in,out] x 进入时的初值及之后的当前近似解。
     * @param[out] residual 每轮覆盖的残差缓冲。
     * @param[out] correction 每轮覆盖的局部校正缓冲。
     * @pre 向量等长且满足借入操作的设备、存储和别名契约。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * blockRelaxationSweeps(2, 0.8, operations, local, rhs, x, residual, correction);
     * @endcode
     */
    template <linalg::Scalar T, class Operations, class Local>
        requires requires(Operations& op, Local& local, const Vector<T>& in, Vector<T>& out, T damping) {
            { op.residual(in, in, out) } -> std::same_as<void>;
            { local.apply(in, out) } -> std::same_as<void>;
            { op.axpy(damping, in, out) } -> std::same_as<void>;
        }
    void blockRelaxationSweeps(int sweeps, T damping, Operations& operations, Local& local, const Vector<T>& rhs,
                               Vector<T>& x, Vector<T>& residual, Vector<T>& correction) {
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            operations.residual(rhs, x, residual);
            local.apply(residual, correction);
            operations.axpy(damping, correction, x);
        }
    }
} // namespace emberfield::algorithms
