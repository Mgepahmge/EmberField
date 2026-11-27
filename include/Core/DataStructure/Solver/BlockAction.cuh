/**
 * @file include/Core/DataStructure/Solver/BlockAction.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 局部块执行动作的数据协议。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
namespace emberfield::preconditioner::detail {
    /**
     * @enum BlockAction
     * @brief 单向SOR、对称SOR和Cholesky局部动作。
     */
    enum class BlockAction {
        ForwardSor, //!< 前向局部 SOR。
        BackwardSor, //!< 反向局部 SOR。
        Ssor, //!< 局部对称 SOR。
        Cholesky //!< 局部三角求解。
    };
} // namespace emberfield::preconditioner::detail
