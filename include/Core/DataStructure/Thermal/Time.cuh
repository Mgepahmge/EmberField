/** @file Time.cuh @brief 时间推进的数据与候选区间。 */
#pragma once
#include <cstddef>
namespace emberfield::problem {
    /** @brief 实际推进区间，最后一步可能较短。@code auto s=nextTimeStep(t,0,0); @endcode */
    struct TimeStep {
        std::size_t index_{}; ///< 从1开始的步编号。
        double start_{}; ///< 区间起点秒数。
        double end_{}; ///< 区间终点秒数。
        double duration_{}; ///< 实际正步长秒数。
    };
    /** @brief 调度的可写数值状态，不拥有事件数组。@code ThermalScheduleState state{}; @endcode */
    struct ThermalScheduleState {
        double current_{}; ///< 已接受时刻。
        std::size_t nominal_{1}, event_{}, completed_{}; ///< 名义节点、事件位置、已接受步数。
    };
} // namespace emberfield::problem
