/** @file AmgCycle.cuh @brief 多重网格循环选择。 */
#pragma once
namespace emberfield {
    /** @brief V单次校正、W双次粗校正、F嵌套初值后V校正。 */
    enum class AmgCycle { V, W, F };
} // namespace emberfield
