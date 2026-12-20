/**
 * @file src/Core/Algorithms/Thermal/Picard.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 按候选真实残差推进步内 Picard 迭代。
 */
#include <Core/Algorithms/Thermal/Picard.cuh>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace emberfield::algorithms::thermal {
    using namespace emberfield::thermal;

    namespace {
        double enthalpyBudget(double target, std::optional<double> dt, double volume) {
            if (!dt) {
                return 0;
            }
            int targetExponent = 0, timeExponent = 0, volumeExponent = 0;
            const auto targetFraction = std::frexp(target, &targetExponent);
            const auto timeFraction = std::frexp(*dt, &timeExponent);
            const auto volumeFraction = std::frexp(volume, &volumeExponent);
            const double budget = std::scalbn(0.1 * targetFraction * timeFraction / volumeFraction,
                                              targetExponent + timeExponent - volumeExponent);
            if (!std::isfinite(budget) || budget <= 0) {
                throw std::overflow_error("积分点焓差预算不可表示");
            }
            return budget;
        }
    } // namespace

    PicardReport runPicard(const PicardActions& actions, double absoluteTolerance, double relativeTolerance,
                           std::size_t maxIterations, std::optional<double> timeStep, double volume) {
        if (!std::isfinite(absoluteTolerance) || absoluteTolerance <= 0 || !std::isfinite(relativeTolerance) ||
            relativeTolerance < 0 || relativeTolerance >= 1 || !maxIterations ||
            (timeStep && (!std::isfinite(*timeStep) || *timeStep <= 0 || !std::isfinite(volume) || volume <= 0))) {
            throw std::invalid_argument("Picard 步内配置非法");
        }
        PicardReport report{PicardStatus::iterationLimit, 0, 0, {}, {}, {}};
        const auto cancelled = [&] { return actions.cancelled_ && actions.cancelled_(); };
        if (cancelled()) {
            report.status_ = PicardStatus::cancelled;
            return report;
        }

        const auto accepted = [&] {
            const auto& r = *report.residual_;
            return r.freeNorm_ <= report.threshold_ && r.enthalpyPowerError_ <= report.threshold_ - r.freeNorm_;
        };
        report.residual_ = actions.evaluate_(enthalpyBudget(absoluteTolerance, timeStep, volume));
        report.threshold_ = std::max(absoluteTolerance, relativeTolerance * report.residual_->freeNorm_);
        if (cancelled()) {
            report.status_ = PicardStatus::cancelled;
            return report;
        }
        if (accepted()) {
            report.status_ = PicardStatus::converged;
            return report;
        }

        const double ceiling = 0.1 * report.threshold_;
        if (ceiling <= 0) {
            throw std::overflow_error("Picard 线性子问题的残差上限不可表示");
        }
        const double budget = enthalpyBudget(report.threshold_, timeStep, volume);
        while (report.iterations_ < maxIterations) {
            ++report.iterations_;
            auto [linear, checked, target] = actions.solveLinear_(ceiling);
            report.linear_ = linear;
            report.checkedLinearResidual_ = checked;
            if (cancelled()) {
                report.status_ = PicardStatus::cancelled;
                return report;
            }
            if (linear.status_ != SolveStatus::Converged || !checked || !std::isfinite(*checked) ||
                *checked > std::min(target, ceiling)) {
                report.status_ = PicardStatus::linearFailure;
                return report;
            }
            const bool changed = actions.relax_();
            report.residual_ = actions.evaluate_(budget);
            if (cancelled()) {
                report.status_ = PicardStatus::cancelled;
                return report;
            }
            if (accepted()) {
                report.status_ = PicardStatus::converged;
                return report;
            }
            if (!changed) {
                report.status_ = PicardStatus::stalled;
                return report;
            }
        }
        return report;
    }
} // namespace emberfield::algorithms::thermal
