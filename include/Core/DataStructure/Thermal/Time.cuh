/**
 * @file include/Core/DataStructure/Thermal/Time.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义热传导时间步和调度游标值。
 *
 * @details 候选步记录序号、起止时刻和持续时间，状态保存已接受位置及事件索引。Core 时间推进使用这些类型验证并提交候选。
 */
#pragma once
#include <cstddef>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::TimeStep
     * @brief 实际推进区间，最后一步可能较短。
     * @code
     * auto s=nextTimeStep(t,0,0);
     * @endcode
     */
    struct TimeStep {
        std::size_t index_{}; //!< 从1开始的步编号。
        double start_{}; //!< 区间起点秒数。
        double end_{}; //!< 区间终点秒数。
        double duration_{}; //!< 实际正步长秒数。
    };
    /**
     * @struct emberfield::problem::ThermalScheduleState
     * @brief 调度的可写数值状态，不拥有事件数组。
     * @code
     * ThermalScheduleState state{};
     * @endcode
     */
    struct ThermalScheduleState {
        double current_{}; //!< 已接受时刻。
        std::size_t nominal_{1}, //!< 下一名义时间节点的序号。
            event_{}, //!< 下一个待处理事件的位置。
            completed_{}; //!< 已接受的时间步数。
    };
} // namespace emberfield::problem
