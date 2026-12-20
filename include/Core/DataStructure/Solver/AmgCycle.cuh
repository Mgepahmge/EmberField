/**
 * @file include/Core/DataStructure/Solver/AmgCycle.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义代数多重网格在层次之间的访问模式。
 *
 * @details 循环类型描述每层如何产生粗层近似解并将其回传。各模式沿用同一层次、平滑器与最粗层求解接口。
 */
#pragma once

namespace emberfield {
    /**
     * @enum AmgCycle
     * @brief 选择 AMG 的 V、W 或 F 循环。
     *
     * @details V 与 W 在当前非最粗层预平滑后下传残差，再延拓粗层校正并后平滑。
     * W 第二次访问同一粗层时复用第一次得到的粗层解。F 在嵌套阶段下传右端项，
     * 逐层回传所得近似解，并在该近似解上执行 V 循环。递归到最粗层时调用粗层求解。
     *
     * @see emberfield::algorithms::multigrid::executeCycle
     */
    enum class AmgCycle {
        V, //!< 每个非最粗层对下一粗层执行一次 V 循环。
        W, //!< 每个非最粗层对下一粗层执行两次 W 循环，第二次沿用粗层解。
        F //!< 用粗层 F 循环提供嵌套初值，回到当前层执行 V 循环。
    };
} // namespace emberfield
