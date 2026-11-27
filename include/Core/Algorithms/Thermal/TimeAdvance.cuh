/** @file TimeAdvance.cuh @brief 在借用事件及状态上推进热传导时间区间。 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Thermal/Time.cuh>
#include <span>
namespace emberfield::algorithms::thermal {
    /** @brief 从起点计算名义时间，避免反复累加漂移。
     * @param options 已验证时间设置。@param index 正名义编号。@pre 设置已校验。
     * @return 有限节点，末点按舍入容差吸附；范围错误overflow_error。@code auto t=nominalPoint(options,1); @endcode */
    double nominalPoint(const problem::TimeOptions& options, std::size_t index);
    /** @brief 查看下一个事件分割区间，不写状态。
     * @param options 时间设置。@param events 已排序唯一事件。@param state 已接受状态。
     * @pre 状态来自同源调度，事件覆盖调用。@return 终点为空；预算/不可推进抛标准异常。
     * @code auto next=peekTimeStep(options,events,state); @endcode */
    std::optional<problem::TimeStep> peekTimeStep(const problem::TimeOptions& options, std::span<const double> events,
                                                  const problem::ThermalScheduleState& state);
    /** @brief 校验精确候选后原位提交调度状态。
     * @param options 设置。@param events 同源事件。@param step 候选。@param state 可写状态。
     * @pre 无并发推进。@note 无；候选错配invalid_argument，失败不修改状态。
     * @code acceptTimeStep(options,events,step,state); @endcode */
    void acceptTimeStep(const problem::TimeOptions& options, std::span<const double> events,
                        const problem::TimeStep& step, problem::ThermalScheduleState& state);
} // namespace emberfield::algorithms::thermal
