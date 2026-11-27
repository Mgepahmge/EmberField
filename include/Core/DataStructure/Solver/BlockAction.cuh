/** @file BlockAction.cuh @brief 局部块执行动作的数据协议。 */
#pragma once
namespace emberfield::preconditioner::detail {
    /** @brief 单向SOR、对称SOR和Cholesky局部动作。 */
    enum class BlockAction { ForwardSor, BackwardSor, Ssor, Cholesky };
} // namespace emberfield::preconditioner::detail
