/**
 * @file include/Core/DataStructure/Solver/BlockAction.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 GPU 局部块求解动作。
 *
 * @details 枚举区分正扫、反扫、对称松弛与分解等局部计算选择，供预条件准备和设备执行统一解释。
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
