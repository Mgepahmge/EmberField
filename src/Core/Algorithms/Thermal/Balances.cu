#include <Core/Algorithms/Thermal/Balances.cuh>
#include <Core/Algorithms/Thermal/ScalarField.cuh>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace emberfield::algorithms::thermal {
    using problem::FluxBoundary;
    using problem::TemperatureBoundary;

    BoundaryPowerQuadrature integrateBoundaryPowerSample(std::span<const std::uint64_t> dofs,
                                                         std::span<const double> weights,
                                                         std::span<const double> traceValues, double scale,
                                                         const problem::BoundaryCondition& boundary, double time) {
        BoundaryPowerQuadrature result{};
        auto& fixed = result.fixed_;
        auto& unit = result.unit_;
        fixed.count_ = unit.count_ = static_cast<unsigned>(dofs.size());
        std::copy(dofs.begin(), dofs.end(), fixed.dofs_);
        std::copy(dofs.begin(), dofs.end(), unit.dofs_);

        const auto* flux = std::get_if<FluxBoundary>(&boundary.value_);
        const auto* convection = flux ? nullptr : &std::get<problem::ConvectionBoundary>(boundary.value_);
        const double primary =
            flux ? problem::evaluate(flux->flux_, time) : problem::evaluate(convection->coefficient_, time);
        const double ambient = convection ? problem::evaluate(convection->ambientTemperature_, time) : 0;
        for (std::size_t q = 0; q < weights.size(); ++q) {
            const double w = weights[q] * scale;
            result.area_ += w;
            for (std::size_t a = 0; a < dofs.size(); ++a) {
                unit.weights_[a] += w * traceValues[q * dofs.size() + a];
            }
            if (flux) {
                fixed.constant_ += w * primary;
            }
            else {
                fixed.constant_ -= w * primary * ambient;
                for (std::size_t a = 0; a < dofs.size(); ++a) {
                    fixed.weights_[a] += w * primary * traceValues[q * dofs.size() + a];
                }
            }
        }
        return result;
    }

    double sampleCellSource(std::span<const problem::VolumeSource> sources, std::span<const std::size_t> sourceRows,
                            double time) {
        double value = 0;
        for (const auto row : sourceRows) {
            value += problem::evaluate(sources[row].value_, time);
        }
        return value;
    }

    double sourcePower(std::span<const P1CellSample> cells) {
        double power = 0;
        for (const auto& cell : cells) {
            power += cell.source_ * cell.volume_;
        }
        return power;
    }

    void evaluateDiscretePower(HeatBalanceOperations* spatial, HeatBalanceOperations* capacity,
                               const Vector<double>& temperature, const Vector<double>& load,
                               const Vector<double>* previous, std::optional<double> dt, bool initial,
                               std::span<const std::uint64_t> constrainedDofs, problem::HeatBalanceReport& report) {
        if (capacity) {
            Vector<double> energy(temperature.size());
            capacity->multiply(temperature, energy);
            report.storedEnergyJ_ = sumValues(energy, {});
        }
        if (initial) {
            return;
        }

        Vector<double> residual(temperature.size());
        spatial->multiply(temperature, residual);
        spatial->axpy(-1, load, residual);
        report.storagePowerW_ = 0;
        if (previous) {
            auto change = temperature;
            capacity->axpy(-1, *previous, change);
            Vector<double> power(temperature.size());
            capacity->multiply(change, power);
            report.storagePowerW_ = sumValues(power, {}) / *dt;
            spatial->axpy(1 / *dt, power, residual);
        }
        report.dirichletOutW_ = constrainedDofs.empty() ? 0 : -sumValues(residual, constrainedDofs);
    }

    void checkComponents(std::span<const std::size_t> labels, std::span<const std::uint64_t> dirichletDofs,
                         std::span<const unsigned char> convectionComponents, std::span<const double> load,
                         bool hasCapacity, double relative, double absolute,
                         std::span<problem::ComponentCheck> components) {
        for (std::size_t i = 0; i < components.size(); ++i) {
            components[i] = {};
            components[i].component_ = i;
            components[i].hasPositiveConvection_ = convectionComponents[i] != 0;
        }
        for (auto c : labels) {
            ++components[c].dofCount_;
        }
        for (auto d : dirichletDofs) {
            components[labels[d]].hasDirichlet_ = true;
        }
        for (std::size_t i = 0; i < labels.size(); ++i) {
            auto& c = components[labels[i]];
            c.netLoad_ += static_cast<long double>(load[i]);
            c.absoluteLoad_ += std::abs(static_cast<long double>(load[i]));
        }
        for (auto& c : components) {
            c.hasCapacity_ = hasCapacity;
            if (!std::isfinite(c.netLoad_) || !std::isfinite(c.absoluteLoad_)) {
                throw std::overflow_error("分量功率求和溢出");
            }
            c.loadCompatible_ = std::abs(c.netLoad_) <= static_cast<long double>(absolute) + relative * c.absoluteLoad_;
        }
    }

    double sourcePower(std::span<const P1CellSample> cells, std::span<const std::size_t> offsets,
                       std::span<const std::size_t> indices, std::span<const double> sources) {
        double power = 0;
        for (std::size_t row = 0; row < cells.size(); ++row) {
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j) {
                power += sources[indices[j]] * cells[row].volume_;
            }
        }
        return power;
    }

    std::vector<double> boundaryPowers(std::span<const problem::BoundaryCondition> boundaries,
                                       std::span<const BoundaryPowerSample> fixed,
                                       std::span<const BoundaryPowerSample> unit,
                                       std::span<const std::size_t> definitions, std::span<const double> areas,
                                       std::span<const double> primary, std::span<const double> ambient,
                                       const Vector<double>& temperature, std::size_t batchSize) {
        std::vector<double> powers(boundaries.size(), 0);
        for (std::size_t first = 0; first < fixed.size();) {
            const auto count = std::min(batchSize, fixed.size() - first);
            auto samples =
                std::vector<thermal::BoundaryPowerSample>(fixed.begin() + first, fixed.begin() + first + count);
            if (!primary.empty()) {
                for (std::size_t i = 0; i < count; ++i) {
                    const auto row = first + i, definition = definitions[row];
                    samples[i] = unit[row];
                    if (std::holds_alternative<FluxBoundary>(boundaries[definition].value_)) {
                        std::fill(std::begin(samples[i].weights_), std::end(samples[i].weights_), 0);
                        samples[i].constant_ = areas[row] * primary[definition];
                    }
                    else {
                        for (auto& w : samples[i].weights_) {
                            w *= primary[definition];
                        }
                        samples[i].constant_ = -areas[row] * primary[definition] * ambient[definition];
                    }
                }
            }
            auto power = integrateBoundaryPowerBatch(samples, temperature);
            for (std::size_t i = 0; i < count; ++i) {
                powers[definitions[first + i]] += power[i];
            }
            first += count;
        }
        return powers;
    }

    void completeHeatBalance(std::span<const problem::BoundaryCondition> boundaries, std::span<const double> powers,
                             const problem::EnergyOptions& options, bool initial, problem::HeatBalanceReport& e) {
        e.prescribedFluxOutW_ = 0;
        e.convectionOutW_ = 0;
        for (std::size_t i = 0; i < boundaries.size(); ++i) {
            const auto& b = boundaries[i];
            if (std::holds_alternative<TemperatureBoundary>(b.value_)) {
                continue;
            }
            const bool isFlux = std::holds_alternative<FluxBoundary>(b.value_);
            (isFlux ? *e.prescribedFluxOutW_ : *e.convectionOutW_) += powers[i];
            e.boundaries_.push_back({b.id_, isFlux ? "flux" : "convection", powers[i]});
        }
        if (!std::isfinite(*e.sourcePowerW_) || !std::isfinite(*e.prescribedFluxOutW_) ||
            !std::isfinite(*e.convectionOutW_)) {
            throw std::overflow_error("热源或自然边界总功率非有限");
        }
        if (!initial) {
            e.boundaries_.push_back({"", "temperature", *e.dirichletOutW_});
            e.errorW_ =
                *e.storagePowerW_ + *e.prescribedFluxOutW_ + *e.convectionOutW_ + *e.dirichletOutW_ - *e.sourcePowerW_;
            e.toleranceW_ = options.absoluteToleranceW_ +
                options.relativeTolerance_ *
                    std::max({std::abs(*e.storagePowerW_), std::abs(*e.prescribedFluxOutW_),
                              std::abs(*e.convectionOutW_), std::abs(*e.dirichletOutW_), std::abs(*e.sourcePowerW_)});
            if (!std::isfinite(*e.errorW_) || !std::isfinite(*e.toleranceW_)) {
                throw std::overflow_error("热量平衡非有限");
            }
            e.status_ = std::abs(*e.errorW_) <= *e.toleranceW_ ? "passed" : "warning";
        }
    }

    double selectRegionCells(std::span<const mesh::CellRef> active, std::span<const mesh::CellRef> selected,
                             std::span<const P1CellSample> cells, std::vector<std::size_t>& rows) {
        double volume = 0;
        for (std::size_t row = 0; row < active.size(); ++row) {
            if (std::binary_search(selected.begin(), selected.end(), active[row])) {
                rows.push_back(row);
                volume += cells[row].volume_;
            }
        }
        return volume;
    }

    double regionStatisticValue(const RegionStatistics& stats, problem::RegionStatistic statistic) {
        using problem::RegionStatistic;
        switch (statistic) {
        case RegionStatistic::TemperatureMin:
            return stats.minimum_;
        case RegionStatistic::TemperatureMax:
            return stats.maximum_;
        case RegionStatistic::TemperatureMean:
            return stats.integral_ / stats.volume_;
        case RegionStatistic::StoredEnergy:
            return stats.energy_;
        }
        throw std::invalid_argument("未知区域统计量");
    }

    RegionStatistics reduceSelectedRegion(std::span<const P1CellSample> cells, std::span<const std::size_t> rows,
                                          const Vector<double>& temperature, std::size_t batchSize) {

        emberfield::thermal::RegionStatistics combined{INFINITY, -INFINITY, 0, 0, 0};
        for (std::size_t first = 0; first < rows.size();) {
            const auto count = std::min(batchSize, rows.size() - first);
            std::vector<thermal::P1CellSample> selectedCells(count);
            std::vector<double> volumes(count);
            for (std::size_t j = 0; j < count; ++j) {
                const auto row = rows[first + j];
                selectedCells[j] = cells[row];
                volumes[j] = cells[row].volume_;
            }
            const auto selected = evaluateP1Gradient(selectedCells, temperature);
            const auto batch = reduceRegion(selected, volumes);
            combined.minimum_ = std::min(combined.minimum_, batch.minimum_);
            combined.maximum_ = std::max(combined.maximum_, batch.maximum_);
            combined.integral_ += batch.integral_;
            combined.energy_ += batch.energy_;
            combined.volume_ += batch.volume_;
            first += count;
        }
        return combined;
    }

} // namespace emberfield::algorithms::thermal
