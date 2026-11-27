/**
 * @file include/Core/DataStructure/Solver/AmgCycle.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 多重网格循环选择。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
namespace emberfield {
    /**
     * @enum AmgCycle
     * @brief V单次校正、W双次粗校正、F嵌套初值后V校正。
     */
    enum class AmgCycle {
        V, //!< 每个细层执行一次粗层访问。
        W, //!< 每个细层执行两次粗层访问。
        F //!< 先执行 F 递归，再执行 V 递归。
    };
} // namespace emberfield
