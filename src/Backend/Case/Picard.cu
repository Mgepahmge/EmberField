/**
 * @file src/Backend/Case/Picard.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备资源并执行一个变物性 Picard 步。
 */
#include <Backend/Case/Picard.cuh>
#include <Core/Algorithms/Thermal/Picard.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <cmath>

namespace emberfield::problem {
    PicardStepResult solvePicardStep(systems::CandidateEvaluation& evaluation, const Vector<double>& initial,
                                     std::span<const std::uint64_t> dofs, std::span<const double> prescribed,
                                     const LinearOptions& linear, const PicardOptions& options,
                                     const std::function<bool()>& cancelled, IterationObserver<double>* observer) {
        EMBERFIELD_NVTX_SCOPE("emberfield::problem::solvePicardStep");
        if (!std::isfinite(options.relaxation_) || options.relaxation_ <= 0 || options.relaxation_ > 1) {
            throw std::invalid_argument("Picard 松弛系数必须位于 (0,1]");
        }
        if (cancelled && cancelled()) {
            return {{thermal::PicardStatus::cancelled, 0, 0, {}, {}, {}}, {}};
        }

        auto temperature = systems::projectTemperatureState(initial, dofs, prescribed);
        std::vector<unsigned char> mask(temperature.size(), 0);
        for (const auto row : dofs) {
            mask[row] = 1;
        }
        const CudaBuffer<unsigned char> constrained(mask);
        CudaBuffer<int> changed(1);
        SolveSession session(linear, observer);

        const algorithms::thermal::PicardActions actions{
            [&](double budget) { return evaluation.evaluate(temperature, budget); },
            [&](double ceiling) -> std::tuple<SolveResult<double>, std::optional<double>, double> {
                const auto frozen = evaluation.buildFrozenSystem();
                const auto target = session.prepareCapped(frozen, temperature, ceiling);
                const auto report = session.solve(frozen.rhs());
                if (report.status_ != SolveStatus::Converged) {
                    return {report, std::nullopt, target};
                }
                const auto checked = session.projectAndCheck(frozen.rhs(), dofs, prescribed);
                return {report, checked, target};
            },
            [&] {
                return operators::system::relaxTemperature(temperature.size(), session.candidate().deviceData(),
                                                           constrained.deviceData(), options.relaxation_,
                                                           temperature.deviceData(), changed);
            },
            cancelled};
        auto report =
            algorithms::thermal::runPicard(actions, options.absoluteTolerance_, options.relativeTolerance_,
                                           options.maxIterations_, evaluation.timeStep(), evaluation.volume());
        if (report.status_ == thermal::PicardStatus::converged) {
            return {std::move(report), std::move(temperature)};
        }
        return {std::move(report), std::nullopt};
    }
} // namespace emberfield::problem
