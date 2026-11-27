/**
 * @file src/Core/Algorithms/Thermal/TimeAdvance.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 名义时间、事件插入及接受后提交递推。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#include <Core/Algorithms/Thermal/TimeAdvance.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace emberfield::algorithms::thermal {
    using problem::TimeOptions;
    double nominalPoint(const TimeOptions& t, std::size_t index) {
        const long double value = static_cast<long double>(t.start_) + static_cast<long double>(index) * t.step_;
        double result = static_cast<double>(std::min(value, static_cast<long double>(t.end_)));
        if (!std::isfinite(result)) {
            throw std::overflow_error("名义时间节点不可表示");
        }
        const double snap = 8 * std::numeric_limits<double>::epsilon() * std::max(std::abs(t.end_), std::abs(t.start_));
        if (result > t.start_ && result < t.end_ && t.end_ - result <= snap) {
            result = t.end_;
        }
        return result;
    }

    std::optional<problem::TimeStep> peekTimeStep(const TimeOptions& t, std::span<const double> events,
                                                  const problem::ThermalScheduleState& s) {
        if (s.current_ == t.end_) {
            return {};
        }
        if (s.completed_ >= t.maxSteps_) {
            throw std::length_error("事件插入后的时间步超过maxSteps");
        }
        const double nominal = nominalPoint(t, s.nominal_);
        const double event = s.event_ < events.size() ? events[s.event_] : t.end_;
        const double end = std::min(nominal, event);
        if (!std::isfinite(end - s.current_) || end <= s.current_) {
            throw std::overflow_error("事件时间步无法严格推进");
        }
        return problem::TimeStep{s.completed_ + 1, s.current_, end, end - s.current_};
    }
    void acceptTimeStep(const TimeOptions& t, std::span<const double> events, const problem::TimeStep& step,
                        problem::ThermalScheduleState& s) {
        auto expected = peekTimeStep(t, events, s);
        if (!expected || expected->index_ != step.index_ || expected->start_ != step.start_ ||
            expected->end_ != step.end_ || expected->duration_ != step.duration_) {
            throw std::invalid_argument("时间游标候选错配");
        }
        auto next = s;
        next.current_ = step.end_;
        ++next.completed_;
        if (next.current_ == nominalPoint(t, next.nominal_) && next.current_ != t.end_) {
            if (next.nominal_ == std::numeric_limits<std::size_t>::max()) {
                throw std::overflow_error("名义时间编号溢出");
            }
            ++next.nominal_;
        }
        while (next.event_ < events.size() && events[next.event_] == next.current_) {
            ++next.event_;
        }
        s = next;
    }
} // namespace emberfield::algorithms::thermal
