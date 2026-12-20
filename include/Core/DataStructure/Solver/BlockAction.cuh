/**
 * @file include/Core/DataStructure/Solver/BlockAction.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义分块预条件路径中的块内求解动作。
 *
 * @details 局部块准备和设备求解共用该枚举。准备阶段据此选择对角项或分解数据，设备阶段据此选择块内更新规则。
 */
#pragma once

namespace emberfield::preconditioner::detail {
    /**
     * @enum BlockAction
     * @brief 选择独立局部块上的 SOR、对称 SOR 或 Cholesky 动作。
     *
     * @details 每个块使用自身的矩阵条目和右端分量生成校正。单向 SOR 从零校正开始，
     * 每轮沿指定行序原地更新，使用同轮已更新的分量。SSOR 执行前后两个三角扫掠并应用对称松弛缩放。
     * Cholesky 复用准备阶段的块内下三角因子，依次执行前代和回代。
     */
    enum class BlockAction {
        ForwardSor, //!< 按块内行号递增执行给定次数的 SOR 扫掠。
        BackwardSor, //!< 按块内行号递减执行给定次数的 SOR 扫掠。
        Ssor, //!< 用前后扫掠及 omega * (2 - omega) 缩放生成对称松弛校正。
        Cholesky //!< 用同一 Cholesky 因子及其转置依次求解两个三角系统。
    };
} // namespace emberfield::preconditioner::detail
