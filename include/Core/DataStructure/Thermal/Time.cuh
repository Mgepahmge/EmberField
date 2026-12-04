/**
 * @file include/Core/DataStructure/Thermal/Time.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义热传导候选时间步与事件调度状态。
 *
 * @details 时间步保存实际推进区间，调度状态记录最近接受的位置及待处理节点。两者配合实现先试算、验收后推进的时间调度。
 */
#pragma once
#include <cstddef>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::TimeStep
     * @brief 表示从最近接受时刻出发的一次实际推进区间。
     *
     * @details 候选步以秒为单位，满足 end_ > start_，duration_ 为两者之差。
     * 固定步长路径可在终点截短步长。事件调度还可在名义节点之间插入时变条件的分段点，
     * 因此推进公式使用实际 duration_。候选生成时编号等于已接受步数加一。
     * 试算和验收期间应保留候选的原始字段，提交时会逐项核对。
     *
     * @see emberfield::algorithms::thermal::peekTimeStep
     * @see emberfield::algorithms::thermal::nextFixedTimeStep
     */
    struct TimeStep {
        std::size_t index_{}; //!< 从 1 开始的实际步编号，含事件插入步。
        double start_{}; //!< 上一次接受的时刻，单位为秒。
        double end_{}; //!< 本步候选终点，单位为秒。
        double duration_{}; //!< 有限正步长 end_ - start_，单位为秒。
    };
    /**
     * @struct emberfield::problem::ThermalScheduleState
     * @brief 保存事件感知调度中已接受的时间位置与待处理节点下标。
     *
     * @details 初始化时 current_ 取配置的起始时刻，nominal_ 从 1 开始，completed_ 为零。
     * event_ 指向初始化时首个晚于起点的事件，也可能等于事件数。
     * 名义节点由起点、名义步长和整数 nominal_ 计算。事件插入产生的实际步计入 completed_，
     * 只有到达当前名义节点且尚未结束时才递增 nominal_，因此插入事件后仍沿原名义网格推进。
     *
     * @par 候选与提交
     * peekTimeStep() 根据游标计算下一候选，保留当前状态。试算通过后用同一时间配置和事件序列
     * 调用 acceptTimeStep()，推进已接受时刻、完成步数及相应节点下标。试算失败可直接丢弃候选，
     * 继续保留上次接受的位置。状态按值保存，外部持有用于解释各下标的配置与有序事件序列。
     *
     * @par 使用示例
     * 起点为 0 s，首个名义节点为 1 s。事件将第一步截到 0.5 s。示例在外部验收函数返回真后提交，
     * 否则返回初始游标。tryStep 须指向有效的试算与验收函数。
     * @code{.cpp}
     * #include <Core/Algorithms/Thermal/TimeAdvance.cuh>
     * #include <array>
     *
     * emberfield::problem::ThermalScheduleState scheduleFirstStep(
     *     bool (*tryStep)(const emberfield::problem::TimeStep&)) {
     *     using namespace emberfield::algorithms::thermal;
     *
     *     const emberfield::problem::TimeOptions options{0.0, 2.0, 1.0, 4};
     *     constexpr std::array events{0.5};
     *     auto state = initialScheduleState(options, events);
     *     const auto step = peekTimeStep(options, events, state);
     *     if (step && tryStep(*step)) {
     *         acceptTimeStep(options, events, *step, state);
     *     }
     *     return state;
     * }
     * @endcode
     */
    struct ThermalScheduleState {
        double current_{}; //!< 最近一次接受的时刻，初始为算例起始时刻，单位为秒。
        std::size_t nominal_{1}, //!< 待处理的名义节点序号，从 1 开始。
            event_{}, //!< 待处理事件的零基下标，等于事件数时表示已耗尽。
            completed_{}; //!< 已接受的时间步数。
    };
} // namespace emberfield::problem
