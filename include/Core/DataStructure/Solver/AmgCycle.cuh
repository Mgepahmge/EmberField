/**
 * @file include/Core/DataStructure/Solver/AmgCycle.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 AMG 循环的类型选项。
 *
 * @details 循环枚举供上层配置传递，用来选择 V、W 或 F 对粗层的访问方案，实际递归由 Core 算法执行。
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
