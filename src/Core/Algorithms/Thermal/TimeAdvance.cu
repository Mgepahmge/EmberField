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

    void collectTimeEvents(const problem::CaseDefinition& def, const TimeOptions& time, std::vector<double>& events) {
        const auto appendEvents = [&](const problem::ScalarField& field) {
            if (const auto* table = std::get_if<problem::TimeTableScalar>(&field)) {
                for (const auto& point : table->points_) {
                    if (point[0] >= time.start_ && point[0] <= time.end_) {
                        events.push_back(point[0]);
                    }
                }
            }
        };
        events.clear();
        for (const auto& source : def.sources_) {
            appendEvents(source.value_);
        }
        for (const auto& boundary : def.boundaries_) {
            if (const auto* g = std::get_if<problem::TemperatureBoundary>(&boundary.value_)) {
                appendEvents(g->temperature_);
            }
            else if (const auto* q = std::get_if<problem::FluxBoundary>(&boundary.value_)) {
                appendEvents(q->flux_);
            }
            else {
                const auto& h = std::get<problem::ConvectionBoundary>(boundary.value_);
                appendEvents(h.coefficient_);
                appendEvents(h.ambientTemperature_);
            }
        }
        std::sort(events.begin(), events.end());
        events.erase(std::unique(events.begin(), events.end()), events.end());
    }

    problem::ThermalScheduleState initialScheduleState(const TimeOptions& t, std::span<const double> events) {
        problem::ThermalScheduleState state;
        state.current_ = t.start_;
        if (nominalPoint(t, t.maxSteps_) < t.end_) {
            throw std::length_error("名义时间步超过maxSteps");
        }
        state.event_ = std::upper_bound(events.begin(), events.end(), state.current_) - events.begin();
        return state;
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
    std::optional<problem::TimeStep> nextFixedTimeStep(const problem::TimeOptions& t, double current,
                                                       std::size_t completed) {
        if (!std::isfinite(t.start_) || !std::isfinite(t.end_) || !std::isfinite(t.step_) || t.end_ <= t.start_ ||
            t.step_ <= 0 || !t.maxSteps_ || !std::isfinite(current) || current < t.start_ || current > t.end_ ||
            completed > t.maxSteps_) {
            throw std::invalid_argument("时间推进参数错误");
        }
        if (current == t.end_) {
            return std::nullopt;
        }
        if (completed == t.maxSteps_) {
            throw std::length_error("时间推进超过maxSteps");
        }
        // 从起点与整数步号计算名义终点，避免反复加step积累时间漂移。
        const long double nominal = static_cast<long double>(t.start_) +
            static_cast<long double>(completed + 1) * static_cast<long double>(t.step_);
        double end = static_cast<double>(std::min(nominal, static_cast<long double>(t.end_)));
        // 合并名义终点舍入造成的微小余步，无法前进仍然报错。
        const double snap = 8 * std::numeric_limits<double>::epsilon() * std::max(std::abs(t.end_), std::abs(current));
        if (end > current && end < t.end_ && t.end_ - end <= snap) {
            end = t.end_;
        }
        const double duration = end - current;
        if (!std::isfinite(end) || !std::isfinite(duration) || end <= current || end > t.end_) {
            throw std::overflow_error("时间步无法有限且严格地推进");
        }
        return problem::TimeStep{completed + 1, current, end, duration};
    }

    void sampleThermalParameters(const problem::CaseDefinition& def, double time, std::vector<double>& sources,
                                 std::vector<double>& primary, std::vector<double>& ambient,
                                 std::vector<double>& prescribed) {
        using problem::ConvectionBoundary;
        using problem::FluxBoundary;
        using problem::TemperatureBoundary;
        sources.resize(def.sources_.size());
        for (std::size_t i = 0; i < sources.size(); ++i) {
            sources[i] = evaluate(def.sources_[i].value_, time);
        }
        primary.assign(def.boundaries_.size(), 0);
        ambient.assign(def.boundaries_.size(), 0);
        prescribed.assign(def.boundaries_.size(), 0);
        for (std::size_t i = 0; i < def.boundaries_.size(); ++i) {
            const auto& boundary = def.boundaries_[i];
            if (const auto* g = std::get_if<TemperatureBoundary>(&boundary.value_)) {
                prescribed[i] = evaluate(g->temperature_, time);
            }
            else if (const auto* q = std::get_if<FluxBoundary>(&boundary.value_)) {
                primary[i] = evaluate(q->flux_, time);
            }
            else {
                const auto& h = std::get<ConvectionBoundary>(boundary.value_);
                primary[i] = evaluate(h.coefficient_, time);
                ambient[i] = evaluate(h.ambientTemperature_, time);
                if (!std::isfinite(primary[i] * ambient[i])) {
                    throw std::overflow_error("对流h*T∞溢出: " + boundary.id_);
                }
            }
        }
    }

    void resolveThermalConstraints(std::span<const std::uint64_t> dofs, std::span<const std::size_t> offsets,
                                   std::span<const std::size_t> indices, std::span<const double> prescribed,
                                   std::span<double> result) {
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            const auto begin = offsets[i], end = offsets[i + 1];
            if (begin >= end || end > indices.size() || indices[begin] >= prescribed.size()) {
                throw std::out_of_range("时变规定温度关联越界");
            }
            const double value = prescribed[indices[begin]];
            for (auto j = begin; j < end; ++j) {
                if (prescribed[indices[j]] != value) {
                    throw std::domain_error("时变规定温度冲突 DOF " + std::to_string(dofs[i]));
                }
            }
            result[i] = value;
        }
    }

    std::size_t countTimeSteps(const problem::TimeOptions& time, std::span<const double> events,
                               problem::ThermalScheduleState state) {
        while (auto step = peekTimeStep(time, events, state)) {
            acceptTimeStep(time, events, *step, state);
        }
        return state.completed_;
    }

} // namespace emberfield::algorithms::thermal
