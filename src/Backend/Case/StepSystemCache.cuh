/**
 * @file src/Backend/Case/StepSystemCache.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 单个热运行实例的最近后向Euler计划缓存。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#pragma once
#include <Backend/Case/Temporal.cuh>
#include <Backend/Thermal/LinearSystem/StepPlan.cuh>
/**
 * @brief 热运行内部时间系统缓存。 */
namespace emberfield::problem::detail {
    /**
     * @class emberfield::problem::detail::ThermalStepSystemCache
     * @brief 同源不可变S/M、精确dt与固定约束集决定缓存身份；旧读者不受覆盖。
     * @code
     * ThermalStepSystemCache cache; auto system=cache.build(n,old,state,step);
     * @endcode
     */
    class ThermalStepSystemCache {
    public:
        /*!
         * @brief 验证历史和当前状态并重建右端。
         * @param[in] numeric 当前模型。
         * @param[in] previous 历史温度。
         * @param[in] old 历史参数。
         * @param[in] step 实际时间段。
         * @pre 同运行实例串行，来源固定。
         * @return 独立系统，失败不更新缓存。
         * @code
         * auto s=cache.build(n,t,old,step);
         * @endcode
         */
        systems::LinearSystem build(const ThermalNumericState& numeric, const Vector<double>& previous,
                                    const EvaluatedThermalState& old, const TimeStep& step);

    private:
        std::optional<ThermalNumericState> owner_; //!< 保留最近S/M强所有权及精确来源。
        double dt_{}; //!< 最近实际步长，精确比较。
        std::unique_ptr<systems::detail::BackwardEulerPlan> plan_; //!< 单个最近系统执行资源。
    };
} // namespace emberfield::problem::detail
