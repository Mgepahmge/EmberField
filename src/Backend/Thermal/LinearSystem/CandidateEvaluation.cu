/**
 * @file src/Backend/Thermal/LinearSystem/CandidateEvaluation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 持有变物性候选的上传数据、历史缓存和跨轮工作区。
 */
#include <Backend/Thermal/LinearSystem/CandidateEvaluation.cuh>
#include <Core/Algorithms/Thermal/CandidateEvaluation.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace emberfield::systems {
    using namespace emberfield::thermal;

    namespace {
        void validateRange(const std::array<double, 2>& range) {
            if (!std::isfinite(range[0]) || !std::isfinite(range[1]) || range[0] < 0 || range[0] >= range[1]) {
                throw std::invalid_argument("候选材料的有效温区非法");
            }
        }

        bool sameRule(const IntegrationView& a, const IntegrationView& b) {
            return a.dofs_ == b.dofs_ && a.dimension_ == b.dimension_ && a.points_ == b.points_ &&
                a.degree_ == b.degree_;
        }

        struct Batch {
            std::size_t firstCell_;
            std::size_t cellCount_;
            unsigned dofs_;
            unsigned pointsPerCell_;
            unsigned dimension_;
            unsigned degree_;
            CudaBuffer<double> weights_, values_, gradients_, scales_;
            CudaBuffer<TemperatureSample> points_;
            CudaBuffer<std::size_t> materials_;
            CudaBuffer<PointTemperature> previous_, current_;
            CudaBuffer<MaterialPointSample> samples_;
            CudaBuffer<double> conductivity_, capacity_, storage_;
            CudaBuffer<MaterialElementStatus> status_;

            Batch(std::size_t first, std::span<const CandidateCellInput> cells, const assembly::AssemblyPlan& plan,
                  const Vector<double>* history) :
                firstCell_(first), cellCount_(cells.size()),
                dofs_(static_cast<unsigned>(cells.front().integration_.dofs_)),
                pointsPerCell_(static_cast<unsigned>(cells.front().integration_.points_)),
                dimension_(cells.front().integration_.dimension_), degree_(cells.front().integration_.degree_) {
                std::vector<double> weights, values, gradients, scales;
                std::vector<TemperatureSample> points;
                std::vector<std::size_t> materials;
                const auto pointCount = emberfield::detail::checkedProduct(cellCount_, pointsPerCell_);
                weights.reserve(pointCount);
                if (history) {
                    values.reserve(emberfield::detail::checkedProduct(pointCount, dofs_));
                }
                gradients.reserve(emberfield::detail::checkedProduct(pointCount, dofs_ * dimension_));
                scales.reserve(cellCount_);
                points.reserve(pointCount);
                materials.reserve(pointCount);
                for (std::size_t e = 0; e < cellCount_; ++e) {
                    const auto& input = cells[e];
                    const auto& table = input.integration_;
                    const auto& stencil = plan.stencils()[first + e];
                    weights.insert(weights.end(), table.weights_.begin(), table.weights_.end());
                    gradients.insert(gradients.end(), table.gradients_.begin(), table.gradients_.end());
                    if (history) {
                        values.insert(values.end(), table.values_.begin(), table.values_.end());
                    }
                    scales.push_back(input.sectionScale_);
                    for (unsigned q = 0; q < pointsPerCell_; ++q) {
                        TemperatureSample point{};
                        point.count_ = dofs_;
                        std::ranges::copy(stencil, point.dofs_);
                        std::copy_n(table.values_.data() + std::size_t(q) * dofs_, dofs_, point.weights_);
                        points.push_back(point);
                        materials.push_back(input.material_);
                    }
                }

                weights_ = CudaBuffer<double>(weights);
                values_ = CudaBuffer<double>(values);
                gradients_ = CudaBuffer<double>(gradients);
                scales_ = CudaBuffer<double>(scales);
                points_ = CudaBuffer<TemperatureSample>(points);
                materials_ = CudaBuffer<std::size_t>(materials);
                current_ = CudaBuffer<PointTemperature>(pointCount);
                samples_ = CudaBuffer<MaterialPointSample>(pointCount);
                conductivity_ = CudaBuffer<double>(emberfield::detail::checkedProduct(cellCount_, dofs_ * dofs_));
                status_ = CudaBuffer<MaterialElementStatus>(cellCount_);
                if (history) {
                    capacity_ = CudaBuffer<double>(conductivity_.size());
                    storage_ = CudaBuffer<double>(emberfield::detail::checkedProduct(cellCount_, dofs_));
                    previous_ = CudaBuffer<PointTemperature>(pointCount);
                    operators::thermal::interpolateMaterialTemperaturesBatch(points_.deviceData(),
                                                                             history->deviceData(), history->size(),
                                                                             previous_.deviceData(), pointCount);
                }
            }

            void evaluate(const CudaBuffer<MaterialSamplingLaw>& laws, const Vector<double>& temperature,
                          double tolerance) {
                const MaterialElementBatchView geometry{cellCount_,
                                                        dofs_,
                                                        pointsPerCell_,
                                                        dimension_,
                                                        degree_,
                                                        weights_.deviceData(),
                                                        values_.deviceData(),
                                                        gradients_.deviceData(),
                                                        scales_.deviceData(),
                                                        samples_.deviceData()};
                const MaterialElementBatchOutput output{conductivity_.deviceData(), capacity_.deviceData(),
                                                        storage_.deviceData(), status_.deviceData()};
                algorithms::thermal::evaluateMaterialElementBatch(
                    points_.deviceData(), materials_.deviceData(), laws.deviceData(), laws.size(),
                    temperature.deviceData(), temperature.size(), previous_.deviceData(), tolerance,
                    current_.deviceData(), samples_.deviceData(), geometry, output);
            }

            CandidateElementBatch contributions() const {
                return {firstCell_, status_, conductivity_, capacity_.empty() ? nullptr : &capacity_,
                        storage_.empty() ? nullptr : &storage_};
            }
        };
    } // namespace

    struct CandidateEvaluation::Impl {
        CandidateAssembly assembly_;
        int device_;
        std::size_t nodeCount_;
        std::optional<double> timeStep_;
        std::vector<DeviceScalarFunction> programs_;
        CudaBuffer<MaterialSamplingLaw> laws_;
        std::vector<Batch> batches_;
        std::vector<CandidateElementBatch> contributions_;
        double volume_ = 0;
        bool ready_ = false;

        expression::ProgramView upload(const ScalarFunction& function) {
            auto& program = programs_.emplace_back(function.upload());
            return program.view();
        }

        Impl(const std::shared_ptr<const assembly::AssemblyPlan>& plan, std::span<const CandidateCellInput> cells,
             std::span<const CandidateMaterialInput> materials, const Matrix& convection, const Vector<double>& load,
             std::span<const std::uint64_t> dofs, std::span<const double> prescribed,
             std::optional<CandidateHistory> history, std::size_t maxBatchCells) :
            assembly_(plan, cells.size(), convection, load, dofs, prescribed, history), device_(load.deviceId()),
            nodeCount_(plan->dofCount()), timeStep_(history ? std::optional{history->timeStep_} : std::nullopt) {
            if (materials.empty() || maxBatchCells == 0 ||
                maxBatchCells > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("候选评估的材料表或批次上限非法");
            }

            long double volume = 0;
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const auto& input = cells[i];
                const auto& t = input.integration_;
                if (t.side_ || (t.dimension_ != 2 && t.dimension_ != 3) || t.dofs_ != t.dimension_ + 1 ||
                    t.dofs_ != plan->stencils()[i].size() || !t.points_ ||
                    t.points_ > std::numeric_limits<unsigned>::max() || t.degree_ < (timeStep_ ? 2u : 1u) ||
                    input.material_ >= materials.size() || !std::isfinite(input.sectionScale_) ||
                    input.sectionScale_ <= 0 || (t.dimension_ == 3 && input.sectionScale_ != 1)) {
                    throw std::invalid_argument("候选单元维数、规则、尺度或材料非法");
                }
                const auto valueCount = emberfield::detail::checkedProduct(t.points_, t.dofs_);
                if (t.weights_.size() != t.points_ || t.values_.size() != valueCount ||
                    t.gradients_.size() != emberfield::detail::checkedProduct(valueCount, t.dimension_)) {
                    throw std::invalid_argument("候选单元积分表形状非法");
                }
                long double measure = 0;
                for (const double weight : t.weights_) {
                    measure += weight;
                }
                if (!(measure > 0 && measure <= DBL_MAX)) {
                    throw std::invalid_argument("候选单元求积测度非法");
                }
                volume += measure * input.sectionScale_;
            }
            volume_ = static_cast<double>(volume);
            if (!std::isfinite(volume_) || volume_ <= 0) {
                throw std::overflow_error("候选活动域体积不可表示");
            }

            std::vector<MaterialSamplingLaw> laws;
            laws.reserve(materials.size());
            for (const auto& material : materials) {
                validateRange(material.conductivityRange_);
                MaterialSamplingLaw law{};
                law.conductivity_ = {upload(material.conductivity_), material.conductivityRange_[0],
                                     material.conductivityRange_[1]};
                if (timeStep_) {
                    validateRange(material.capacityRange_);
                    const auto representation = material.capacityRepresentation_;
                    const bool specific = representation == CapacityRepresentation::specific;
                    if (!material.capacity_ || (!specific && representation != CapacityRepresentation::volumetric) ||
                        (specific && (!std::isfinite(material.density_) || material.density_ <= 0))) {
                        throw std::invalid_argument("候选瞬态材料的容量表示或密度非法");
                    }
                    law.capacity_ = {upload(*material.capacity_), specific ? material.density_ : 1,
                                     material.capacityRange_[0], material.capacityRange_[1]};
                    law.capacityRepresentation_ = representation;
                }
                laws.push_back(law);
            }
            laws_ = CudaBuffer<MaterialSamplingLaw>(laws);

            for (std::size_t first = 0; first < cells.size();) {
                const auto limit = std::min(cells.size() - first, maxBatchCells);
                std::size_t count = 1;
                while (count < limit && sameRule(cells[first].integration_, cells[first + count].integration_)) {
                    ++count;
                }
                batches_.emplace_back(first, cells.subspan(first, count), *plan,
                                      history ? &history->previous_ : nullptr);
                first += count;
            }
            contributions_.reserve(batches_.size());
            for (const auto& batch : batches_) {
                contributions_.push_back(batch.contributions());
            }
        }
    };

    CandidateEvaluation::CandidateEvaluation(std::shared_ptr<const assembly::AssemblyPlan> plan,
                                             std::span<const CandidateCellInput> cells,
                                             std::span<const CandidateMaterialInput> materials,
                                             const Matrix& convection, const Vector<double>& load,
                                             std::span<const std::uint64_t> dofs, std::span<const double> prescribed,
                                             std::optional<CandidateHistory> history, std::size_t maxBatchCells) :
        impl_(std::make_unique<Impl>(plan, cells, materials, convection, load, dofs, prescribed, history,
                                     maxBatchCells)) {}

    CandidateEvaluation::~CandidateEvaluation() noexcept = default;

    CandidateResidual CandidateEvaluation::evaluate(const Vector<double>& temperature, double enthalpyTolerance) {
        EMBERFIELD_NVTX_SCOPE("emberfield::systems::CandidateEvaluation::evaluate");
        auto& state = *impl_;
        state.ready_ = false;
        device::require(temperature.values(), state.device_);
        if (temperature.size() != state.nodeCount_ ||
            (state.timeStep_ && (!std::isfinite(enthalpyTolerance) || enthalpyTolerance <= 0))) {
            throw std::invalid_argument("候选温度长度或焓差预算非法");
        }

        for (auto& batch : state.batches_) {
            batch.evaluate(state.laws_, temperature, enthalpyTolerance);
        }
        const auto result = state.assembly_.evaluate(state.contributions_, temperature);
        state.ready_ = true;
        return result;
    }

    LinearSystem CandidateEvaluation::buildFrozenSystem() const {
        if (!impl_->ready_) {
            throw std::logic_error("尚无成功的变物性候选");
        }
        return impl_->assembly_.buildFrozenSystem();
    }

    const Vector<double>& CandidateEvaluation::residual() const {
        if (!impl_->ready_) {
            throw std::logic_error("尚无成功的变物性候选");
        }
        return impl_->assembly_.residual();
    }

    double CandidateEvaluation::volume() const noexcept { return impl_->volume_; }

    std::optional<double> CandidateEvaluation::timeStep() const noexcept { return impl_->timeStep_; }

    std::size_t CandidateEvaluation::batchCount() const noexcept { return impl_->batches_.size(); }

    CandidateSampleBatch CandidateEvaluation::samples(std::size_t batch) const {
        if (!impl_->ready_) {
            throw std::logic_error("尚无成功的变物性候选");
        }
        const auto& entry = impl_->batches_.at(batch);
        return {entry.firstCell_, entry.pointsPerCell_, entry.samples_};
    }
} // namespace emberfield::systems
