/**
 * @file src/Backend/Case/System.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 按编号分量诊断常数零空间，并调度独立GPU系统操作。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/System.cuh>
#include <Core/Algorithms/Thermal/Balances.cuh>
#include <Core/Algorithms/Thermal/TimeAdvance.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
namespace emberfield::problem {
    bool SolvabilityReport::canBuildSystem() const noexcept {
        return !components_.empty() &&
            std::all_of(components_.begin(), components_.end(), [](const ComponentCheck& c) { return c.anchored(); });
    }
    SolvabilityReport checkThermalSolvability(const AssembledThermalModel& m, double relative, double absolute) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::checkThermalSolvability", emberfield::NvtxColor::Yellow);
        if (hasTimeDependentFields(m.plan()->prepared()->bound()->data().definition_)) {
            throw std::invalid_argument("静态可解性接口不接受时变模型；瞬态正容量在演化系统工厂处理");
        }
        if (!std::isfinite(relative) || !std::isfinite(absolute) || relative < 0 || absolute < 0) {
            throw std::invalid_argument("载荷平衡容差必须非负有限");
        }
        const auto& plan = *m.plan()->plan();
        const auto& p = *m.plan()->prepared();
        const auto& labels = plan.components();
        std::vector<unsigned char> convectionComponents(plan.componentCount());
        for (const auto& t : p.conditions()->naturalTerms()) {
            const auto& v = p.bound()->data().definition_.boundaries_[t.definitionIndex()].value_;
            if (const auto* c = std::get_if<ConvectionBoundary>(&v); c && evaluate(c->coefficient_) > 0) {
                for (auto d : t.globalDofs()) {
                    convectionComponents[labels[d]] = 1;
                }
            }
        }
        std::vector<double> load(labels.size());
        m.load().copyToHost(load);
        SolvabilityReport r;
        r.components_.resize(plan.componentCount());
        algorithms::thermal::checkComponents(labels, p.conditions()->constraints().dofs(), convectionComponents, load,
                                             m.capacity().has_value(), relative, absolute, r.components_);
        return r;
    }
    namespace {
        /*!
         * @brief 拒绝未锚定系统并区分不唯一和不相容。
         * @param[in] m 模型。
         * @pre 无。
         * @note 无返回值，未锚定domain_error。
         * @code
         * requireAnchors(m);
         * @endcode
         */
        void requireAnchors(const AssembledThermalModel& m) {
            const auto r = checkThermalSolvability(m);
            for (const auto& c : r.components_) {
                if (!c.anchored()) {
                    throw std::domain_error(
                        "热分量" + std::to_string(c.component_) +
                        (c.loadCompatible_ ? "为平衡纯Neumann，温度不唯一" : "为不平衡纯Neumann，方程不相容"));
                }
            }
        }
    } // namespace
    systems::LinearSystem buildThermalSteadySystem(const AssembledThermalModel& m) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::buildThermalSteadySystem", emberfield::NvtxColor::Yellow);
        if (m.capacity()) {
            throw std::invalid_argument("稳态工厂需要稳态模型");
        }
        requireAnchors(m);
        const auto& c = m.plan()->prepared()->conditions()->constraints();
        return systems::applyDirichlet(systems::buildSteadySystem(m.spatial(), m.load()), c.dofs(), c.temperatures());
    }
    systems::LinearSystem buildThermalStepSystem(const AssembledThermalModel& m, const Vector<double>& previous,
                                                 double dt) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::buildThermalStepSystem", emberfield::NvtxColor::Yellow);
        if (!m.capacity()) {
            throw std::invalid_argument("后向Euler工厂需要瞬态模型");
        }
        requireAnchors(m);
        const auto& c = m.plan()->prepared()->conditions()->constraints();
        if (previous.size() != m.spatial().rowCount()) {
            throw std::invalid_argument("上一时刻温度维度错误");
        }
        systems::validateTemperatureState(previous, c.dofs(), c.temperatures());
        return systems::applyDirichlet(
            systems::buildBackwardEulerSystem(m.spatial(), *m.capacity(), m.load(), previous, dt), c.dofs(),
            c.temperatures());
    }
    std::optional<TimeStep> nextTimeStep(const TimeOptions& t, double current, std::size_t completed) {
        return algorithms::thermal::nextFixedTimeStep(t, current, completed);
    }
} // namespace emberfield::problem
