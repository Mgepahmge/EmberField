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
     *
     * 事件取自表节点，涵盖线性插值及保持前值两种时间表。若 E 为落入闭区间的节点数，收集后排序成本为 O(E log
     * E)，输出可与名义网格重叠，由候选时间步统一处理。
     *
     * @par 收集与去重
     * 逐个读取源定义的 value_。随后按边界变体选择规定温度、外向通量，
     * 或同时读取对流系数和环境温度。对于每个时间表，遍历所有节点并保留
     * start <= t <= end 的节点时间，包含端点以及插值方式未发生跳变的节点。
     * 常量标量场直接略过。收集期间 events 已清空，旧调度的事件不会混入本次结果。
     * 排序后使用精确数值相等进行去重，浮点表示不同但相距很近的两个时刻仍为两个事件。
     * 后续游标初始化跳过起点事件，候选选择负责合并与名义终点完全重合的事件。
     *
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
     *
     * 用最大允许步号的名义节点检查名义网格能否抵达终点，然后二分定位第一个严格晚于起点的事件。该初始化检查尚未计入内部事件引入的额外短步。
     *
     * @par 游标字段与预算
     * 初始 current_ 为区间起点，completed_ 为零，nominal_ 使用默认值一。
     * 调用 nominalPoint(time,maxSteps_) 检查允许的最后一个名义点能否覆盖 end。
     * 检查通过后使用 upper_bound 找到第一个严格大于起点的事件，其下标写入 event_。
     * 若没有剩余事件则 event_ 等于 events.size()，后续按区间终点处理。
     *
     * @par 调用顺序
     * 事件分割可能增加实际完成步数，所以初始预算检查只覆盖名义网格。
     * 调用 countTimeSteps 可在不改变游标的情况下预演实际时间步并验证 maxSteps。
     * 同一 time 和 events 在后续查看与提交期间保持稳定，游标不持有事件数组。
     *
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
     * @brief 计算指定整数编号对应的名义时间节点。
     *
     * @details
     * 以 long double 计算 start+index*step，再裁切到 end 并转换为 double。若结果严格位于起止之间，且距终点不超过
     * 8*epsilon*max(abs(start),abs(end))，则吸附到终点。
     *
     * 该方法使用绝对起点，避免逐步累加引入的漂移。调用方保证配置已检验；节点不可表示时抛出 overflow_error。
     *
     * @param[in] options 已验证时间设置。
     * @param[in] index 正名义编号。
     * @pre 设置已校验。
     * @return 有限的名义时间节点，末点按舍入容差归并至终点。
     * @throws std::overflow_error 名义节点无法表示为有限的 double。
     * @code{.cpp}
     * const auto t = nominalPoint(options, 1);
     * @endcode
     */
    double nominalPoint(const problem::TimeOptions& options, std::size_t index);
    /*!
     * @brief 从已接受游标查看下一个事件分割时间步。
     *
     * @details
     * 若当前时刻已经等于终点，返回空值。否则先检查已提交步数是否达到 maxSteps，再比较 nominalPoint
     * 给出的下一名义节点和下一个未处理事件，缺少事件时使用区间终点。取两者较小值作为候选终点。
     *
     * 候选编号为 completed+1，起点为
     * current，实际长度为终点减起点，要求有限并严格为正。事件落在名义网格内部时产生短步，其后仍使用原有名义编号。查看操作为
     * O(1)，只读游标，允许求解失败后重新查看同一候选。
     *
     * @par 候选生成步骤
     * 1. current_ 等于 end 时返回 nullopt，即使刚好用完预算也属于正常结束。
     * 2. 尚未结束且 completed_ 已达到 maxSteps 时抛出 length_error。
     * 3. 计算 nominalPoint(options,state.nominal_)，读取下一个事件时刻，
     *    当事件索引耗尽时用 end 作为事件候选。
     * 4. 两个候选中取较小值，检查终点严格晚于 current_ 且差值有限。
     *    以 completed_+1 为步号构造 TimeStep，其 duration_ 是实际跨度。
     *
     * @par 名义网格与事件的关系
     * 例如起点为 0 s、终点为 2 s、名义步长为 1 s，事件在 0.4 s 和 1 s。
     * 首次候选到 0.4 s，提交后仍保留下一名义点 1 s，下一候选从 0.4 s 到 1 s。
     * 1 s 同时是名义点和事件时，一次提交同时推进两个索引。
     * 最后一候选从 1 s 到 2 s，总计三步。名义网格的位置始终由起点和名义编号决定。
     * 若相邻事件太近导致跨度无法表示或游标不一致，则严格推进检查会拒绝该候选。
     *
     * @throws std::overflow_error 候选无法形成有限正时间跨度。
     * @throws std::length_error 尚未到终点但耗尽步数预算。
     *
     * @param[in] options 时间设置。
     * @param[in] events 已排序唯一事件。
     * @param[in] state 已接受状态。
     * @pre 状态来自同源调度，事件覆盖调用。
     * @return 下一实际时间步，已抵达终点时返回 std::nullopt。
     * @code{.cpp}
     * auto cursor = initialScheduleState(options, events);
     * const auto planned = countTimeSteps(options, events, cursor);
     * while (const auto next = peekTimeStep(options, events, cursor)) {
     *     // 在 next->end_ 采样参数，使用 next->duration_ 求解。
     *     // 此处假定候选温度已经通过上层接受检查。
     *     acceptTimeStep(options, events, *next, cursor);
     * }
     * // cursor.completed_ 等于 planned。
     * @endcode
     */
    std::optional<problem::TimeStep> peekTimeStep(const problem::TimeOptions& options, std::span<const double> events,
                                                  const problem::ThermalScheduleState& state);
    /*!
     * @brief 校验并提交当前唯一可接受的候选时间步。
     *
     * @details
     * 再次调用
     * peekTimeStep，逐项精确比较编号、起点、终点、时长。若匹配，则复制当前游标，设置新的已接受时刻并增加完成数。如果抵达当前名义节点且尚未结束，检查名义编号溢出后递增编号。随后跳过全部等于本次终点的事件。
     *
     * 最后一次赋值发布新的游标，前述检查或推进异常时原状态保持有效。调用方应在数值计算和候选接受条件满足后调用。相同候选不能重复提交，事件和选项在游标生命周期内须保持一致。
     *
     * @par 提交事务
     * 1. 由当前游标重新生成唯一候选。没有候选或传入记录的任一字段与它不同，
     *    抛出 invalid_argument，已经结束的游标同样不能重复提交。
     * 2. 复制 state，将副本的 current_ 替换为 step.end_，增加 completed_。
     * 3. 若到达名义点且不是最终时刻，检查 nominal_ 是否已达 size_t 上限，
     *    然后增加名义索引。若本次到达内部事件且尚未到名义点，则保持名义索引。
     * 4. 从 event_ 起跳过全部与当前时刻精确相等的事件。
     * 5. 将更新后的副本整体赋回 state，完成调度推进。
     *
     * @par 与求解的配合
     * 查看候选时尚未增加步数，调用者可用候选终点采样热载荷及规定温度，
     * 再用 duration_ 组装并求解后向 Euler 系统。确认候选满足实际接受策略后再提交。
     * 求解失败时保留游标便可再次获得相同的候选。
     * 本函数只提交调度状态，温度历史和结果快照仍由上层会话在自己的接受流程管理。
     *
     * @param[in,out] state 输入已接受游标状态，成功后保存新位置、计数和索引。
     * @throws std::invalid_argument 提供的候选与当前调度不一致。
     *
     * @param[in] options 设置。
     * @param[in] events 同源事件。
     * @param[in] step 候选。
     * @pre 无并发推进。
     * @throws std::overflow_error 名义编号溢出或候选无法推进。
     * @throws std::length_error 实际步数预算耗尽。
     * @note 失败时原游标保持有效。
     * @code{.cpp}
     * acceptTimeStep(options, events, step, state);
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
     *
     * 该路径的吸附阈值取
     * 8*epsilon*max(abs(end),abs(current))。即使配置合法，时间尺度悬殊或双精度舍入也可能使候选与当前位置相同，此时由严格推进检查报告错误。
     *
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
     *
     * 输出数组按定义顺序对齐：源为 W/m³，通量为 W/m²，换热系数为 W/(m²·K)，环境温度与规定温度为
     * K。数组会被调整到本次定义长度。域外取值取决于场自己的策略，失败可留下部分采样。
     *
     * @par 按定义采样
     * 先调整 sources 长度，按体源定义顺序调用标量场求值。
     * 将三个边界数组按边界定义数清零并重新初始化，遍历边界变体：
     * - 规定温度只写 prescribed。
     * - 外向通量只写 primary。
     * - 对流同时写 primary 与 ambient，并检查二者乘积有限。
     * 未被相应边界类型使用的位置保持零。求值使用每个场独立的时间表插值和域外策略。
     * 调用方可把体源及自然边界数组交给积分批次，将 prescribed 交给约束归并。
     * 源与边界定义的顺序在准备至运行期间必须一致，确保压缩来源索引仍有效。
     *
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
     * @brief 将各边界的时刻采样值归并为唯一全局规定温度。
     *
     * @details
     * 逐自由度读取 offsets[i] 至 offsets[i+1] 的来源段，检查段非空、末端不越界及首来源有效。取首个来源的 prescribed
     * 值作为参考，再精确比较段内每一来源。所有值一致后写入 result[i]。
     *
     * 此入口继承准备阶段建立的关联，要求所有来源索引均合法，输出长度与自由度数组一致。数值冲突抛 domain_error
     * 并附带自由度编号。成本与关联总数及自由度数线性相关，失败可能保留先前组的写入。
     *
     * @par 压缩来源关联
     * 每个 dofs[i] 对应一段 indices，段界为 offsets[i] 和 offsets[i+1]。
     * 例如 dofs 为 {7,12}、offsets 为 {0,2,3}、indices 为 {0,2,1}，
     * 表示自由度 7 同时受定义 0、2 约束，自由度 12 受定义 1 约束。
     * 若 prescribed[0] 和 prescribed[2] 同为 300 K，则 result[0] 为 300 K。
     * 若两值不同，报告自由度 7 冲突。温度数值从当前快照数组读取，比较使用精确相等。
     *
     * @par 运行期契约
     * 准备阶段的 mergePrescribedTemperatures 已为各约束建立非空来源段。
     * 本入口检查空段、末端及首来源，但遍历中的其余来源依赖准备阶段保证合法。
     * 输出顺序与 dofs 相同，可由上层用于创建设备规定值和更新消元右端。
     * 每组只有完成全部比较后才写出温度，后续组失败不会撤销先前组的结果。
     *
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
     *
     * 运行时间随剩余实际步数线性增长。返回计数包含 state
     * 中已经完成的步数，由此可在分配结果空间前发现事件分割产生的预算超限。预演中的候选选择和提交异常均直接传播。
     *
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
