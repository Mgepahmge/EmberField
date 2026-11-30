/**
 * @file include/Core/Algorithms/Thermal/TimeAdvance.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算固定及事件分割时间步并采样物理参数。
 *
 * @details
 * 名义步从起点和整步号计算；事件游标可查看候选并校验后提交。参数采样在指定时刻求源、边界和规定温度，检测多来源条件冲突。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Thermal/Time.cuh>
#include <span>
namespace emberfield::algorithms::thermal {
    /*!
     * @brief 从时变源和边界表生成闭区间内的有序事件表。
     * @details 清空调用方的事件数组，依次收集体源、规定温度、外通量以及对流系数和环境温度中的表节点。
     * 只保留起止时刻之间及两端的节点，排序后去除数值完全相等的时刻。同一时刻的多个参数变化
     * 共享一个事件。常量场不产生事件。
     * @param[in] def 已校验的算例定义。
     * @param[in] time 瞬态起止时间及调度选项。
     * @param[in,out] events 由调用方持有的输出数组，已有内容被替换。
     * @pre 时间表节点和区间端点有限，区间与算例一致。
     *
     * @code{.cpp}
     * std::vector<double> events;
     * collectTimeEvents(definition, timeOptions, events);
     * const auto state = initialScheduleState(timeOptions, events);
     * @endcode
     */
    void collectTimeEvents(const problem::CaseDefinition& def, const problem::TimeOptions& time,
                           std::vector<double>& events);
    /*!
     * @brief 校验名义步预算并创建位于起始时刻的事件游标。
     * @details 初始已接受时刻等于区间起点，已提交计数为零，下一名义步的编号为一。
     * 跳过所有不晚于起点的事件，防止产生零长度的第一步。名义网格可以覆盖区间后，
     * 调用方可用 countTimeSteps 预检插入事件后的实际总步数。
     * @param[in] time 已校验的瞬态选项。
     * @param[in] events 同一区间内有序且唯一的事件时刻。
     * @return 可用于 peekTimeStep 和 acceptTimeStep 的独立游标状态。
     * @throws std::length_error 名义步预算不足以抵达终点。
     * @throws std::overflow_error 名义时间节点不可表示。
     *
     * @code{.cpp}
     * const auto initial = initialScheduleState(timeOptions, events);
     * const auto count = countTimeSteps(timeOptions, events, initial);
     * @endcode
     */
    problem::ThermalScheduleState initialScheduleState(const problem::TimeOptions& time,
                                                       std::span<const double> events);

    /*!
     * @brief 从起点计算名义时间，避免反复累加漂移。
     * @param[in] options 已验证时间设置。
     * @param[in] index 正名义编号。
     * @pre 设置已校验。
     * @return 有限节点，末点按舍入容差吸附；范围错误overflow_error。
     * @code
     * auto t=nominalPoint(options,1);
     * @endcode
     */
    double nominalPoint(const problem::TimeOptions& options, std::size_t index);
    /*!
     * @brief 查看下一个事件分割区间，不写状态。
     *
     * @details
     * 用名义步索引从绝对起点计算下一个网格点，再与当前下一个事件比较，取较早者作为候选终点。相同的名义点与事件可由同一个候选步到达。
     *
     * 候选记录当前时刻、下一步号和实际时长。调用者可以在组装及求解完成后提交同一个候选，在失败时保持当前已接受状态。
     *
     * @throws std::overflow_error 候选无法形成有限正时间跨度。
     * @throws std::length_error 尚未到终点但耗尽步数预算。
     *
     * @param[in] options 时间设置。
     * @param[in] events 已排序唯一事件。
     * @param[in] state 已接受状态。
     * @pre 状态来自同源调度，事件覆盖调用。
     * @return 终点为空；预算/不可推进抛标准异常。
     * @code
     * auto next=peekTimeStep(options,events,state);
     * @endcode
     */
    std::optional<problem::TimeStep> peekTimeStep(const problem::TimeOptions& options, std::span<const double> events,
                                                  const problem::ThermalScheduleState& state);
    /*!
     * @brief 校验精确候选后原位提交调度状态。
     *
     * @details
     * 重新计算目前唯一可接受的候选，与传入步记录精确比较。核对成功后在临时状态内前移当前位置和已完成计数，再按本次到达的时间前移名义步索引和事件索引。
     *
     * 最终一次写入新状态，避免将过期、重复或不同时间跨度的步计入调度。调用者先完成数值与输出路径的接受检查，再提交时间推进。
     *
     * @param[in,out] state 输入已接受游标状态，成功后保存新位置、计数和索引。
     * @throws std::invalid_argument 提供的候选与当前调度不一致。
     *
     * @param[in] options 设置。
     * @param[in] events 同源事件。
     * @param[in] step 候选。
     * @pre 无并发推进。
     * @note 无；候选错配invalid_argument，失败不修改状态。
     * @code
     * acceptTimeStep(options,events,step,state);
     * @endcode
     */
    void acceptTimeStep(const problem::TimeOptions& options, std::span<const double> events,
                        const problem::TimeStep& step, problem::ThermalScheduleState& state);
    /*!
     * @brief 根据名义步序号构造下一个实际时间步。
     *
     * @details
     * 从起点加整数步号乘名义步长得到候选终点，以长双精度计算该中间量；随后裁切到给定终点。在终点附近吸收纯舍入造成的微小余步，
     * 同时要求新时刻仍有限并严格晚于当前已接受时刻。
     *
     * 时间已经达到终点时返回空值。调用方可以先查看候选，只有接受后才将当前时刻和已完成步数推进到新值。
     * @param[in] t 有限的起止时间、正步长和正的步数上限。
     * @param[in] current 当前已接受时间，单位 s。
     * @param[in] completed 已提交步数。
     * @return 下一个候选时间步或在终点返回空值。
     * @throws std::invalid_argument 时间范围、步长或当前位置不合法。
     * @throws std::length_error 步数超过上限。
     * @throws std::overflow_error 时间步无法有限且严格推进。
     *
     * @code{.cpp}
     * auto candidate = nextFixedTimeStep(options, acceptedTime, acceptedSteps);
     * @endcode
     */
    std::optional<problem::TimeStep> nextFixedTimeStep(const problem::TimeOptions& t, double current,
                                                       std::size_t completed);
    /*!
     * @brief 在单个时刻采样各源和边界的实际物理参数。
     *
     * @details
     * 按定义顺序重新填充体源值。对自然边界分别写出外向热流、换热系数或环境温度；规定温度单独写出，以便随后对同一自由度检查多个来源。
     * 各边界数组的非对应条目以零填充。
     *
     * 对流项在进入组装前检查 h*T∞
     * 是否可表示。所有输出由调用者管理，采样失败时中间数组可能已写入，未发布的时刻候选应由调用方丢弃。
     * @param[in] def 已验证的内存算例。
     * @param[in] time 当前快照时刻，单位 s。
     * @param[out] sources 按源定义索引排列的功率密度。
     * @param[out] primary 按边界定义排列的外向热流或对流系数。
     * @param[out] ambient 按边界定义排列的环境绝对温度。
     * @param[out] prescribed 按边界定义排列的规定绝对温度。
     * @pre time 在所有使用的场的有效域内，四个输出相互独立。
     * @note 本函数无返回值。
     * @throws std::overflow_error 对流系数与环境温度乘积不可表示。
     *
     * @code{.cpp}
     * sampleThermalParameters(definition, time, sources, primary, ambient, prescribed);
     * @endcode
     */
    void sampleThermalParameters(const problem::CaseDefinition& def, double time, std::vector<double>& sources,
                                 std::vector<double>& primary, std::vector<double>& ambient,
                                 std::vector<double>& prescribed);
    /*!
     * @brief 将时刻采样的规定温度分配给唯一自由度。
     *
     * @details
     * 逐一读取每个自由度的压缩边界来源段，以该段第一个温度为参考，对其余来源进行精确值比较。每组一致后把它的温度写入对应结果位置。
     *
     * 该步骤用于运行时快照检查，区别于准备阶段的温度场等价检查。遇到冲突时较早项可能已经计算，Backend
     * 应丢弃整个未发布快照。
     * @param[in] dofs 规范排序的规定温度自由度。
     * @param[in] offsets 关联段边界，长度为 dofs.size()+1。
     * @param[in] indices 各段内的边界定义位置。
     * @param[in] prescribed 按定义排列的绝对温度采样。
     * @param[out] result 长度为 dofs.size() 的实际规定温度。
     * @pre 每个约束至少有一个有效边界来源。
     * @note 本函数无返回值。
     * @throws std::out_of_range 来源段为空或第一个来源超出数组边界。
     * @throws std::domain_error 相同自由度的温度值在当前时刻冲突。
     *
     * @code{.cpp}
     * resolveThermalConstraints(dofs, offsets, ids, sampled, imposed);
     * @endcode
     */
    void resolveThermalConstraints(std::span<const std::uint64_t> dofs, std::span<const std::size_t> offsets,
                                   std::span<const std::size_t> indices, std::span<const double> prescribed,
                                   std::span<double> result);
    /*!
     * @brief 预演剩余事件分割时间步并返回完成步数。
     *
     * @details
     * 复制当前调度状态，反复查看与接受候选，直到到达终点。预演使用与正式时间推进一致的步长、事件处理和预算检查。
     *
     * 只保留一个候选和复制状态，额外空间与时间步数无关。原游标以及已接受的温度历史由调用者继续管理。
     * @param[in] time 经过验证的时间配置。
     * @param[in] events 同源且有序的分割点。
     * @param[in] state 当前接受状态的值副本。
     * @pre 状态及事件来自同一调度计划。
     * @return 预演结束时的累计完成步数。
     *
     * @code{.cpp}
     * const auto planned = countTimeSteps(time, events, initialState);
     * @endcode
     */
    std::size_t countTimeSteps(const problem::TimeOptions& time, std::span<const double> events,
                               problem::ThermalScheduleState state);
} // namespace emberfield::algorithms::thermal
