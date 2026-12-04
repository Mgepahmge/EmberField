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
     * @brief 从给定初值出发执行固定次数的分块残差校正。
     *
     * @details
     * 将完整矩阵 A 按局部动作的划分理解为块对角部分与块间耦合部分。每轮先通过 operations.residual 计算全局残差
     * r=b-Ax，再调用 local.apply 得到各块独立求解产生的校正 c，最后通过 AXPY 执行
     * x←x+ωc。下一轮重新计算完整残差，使块间耦合通过残差传递。
     *
     * 局部动作可以使用不同的块内求解策略，其具体扫描次数和松弛参数独立于本入口的 sweeps 与
     * damping。外层扫描以调用方提供的 x
     * 为初值，适合在多重网格平滑阶段继续修正已有近似解。每轮包含一次全局残差计算、一次局部求解和一次向量更新。扫描次数非正时循环不执行。执行期间无需创建向量，调用方可跨多次调用复用工作区。
     *
     * 本入口按固定次数执行，收敛判定由外层控制。若借用操作抛出异常，已经完成的扫描及部分工作区写入可能保留。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar。
     * @tparam Operations 提供 residual 和 axpy 的运算对象类型。
     * @tparam Local 提供 apply(rhs, solution) 的局部求解动作类型。
     * @param[in] sweeps 外层残差校正次数。
     * @param[in] damping 外层校正权重 ω。
     * @param[in,out] operations 已绑定完整矩阵的运算对象。
     * @param[in,out] local 按同一矩阵准备的局部动作，可更新内部缓存。
     * @param[in] rhs 长度与矩阵阶数一致的只读右端项。
     * @param[in,out] x 进入时为初值，退出时保存最后一轮校正后的解。
     * @param[out] residual 最后一轮更新前的残差，零轮时不写入。
     * @param[out] correction 最后一轮局部校正量，零轮时不写入。
     * @pre 各向量等长、设备一致且满足借用操作的别名要求。
     * @note 下层残差计算、局部动作或向量更新的异常直接传播。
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
