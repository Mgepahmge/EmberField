/**
 * @file src/Backend/Thermal/LinearSystem/CandidateAssembly.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理变物性全局装配和候选残差的可复用资源。
 */
#include <Backend/FEM/Assembly/Operations.cuh>
#include <Backend/Thermal/LinearSystem/CandidateAssembly.cuh>
#include <Core/Algorithms/Thermal/CandidateResidual.cuh>
#include <Core/Algorithms/Thermal/SystemAssembly.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <Core/Operators/Sparse/SpmvResources.cuh>
#include <cmath>
#include <limits>

namespace emberfield::systems {
    CandidateAssemblyError::CandidateAssemblyError(std::size_t cell, thermal::MaterialElementStatus status) :
        std::runtime_error("变物性单元积分失败，体单元 " + std::to_string(cell)), cell_(cell), status_(status) {}

    struct CandidateAssembly::Impl {
        std::shared_ptr<const assembly::AssemblyPlan> plan_;
        std::size_t cellCount_;
        std::shared_ptr<assembly::detail::DeviceAssemblyPlan> execution_;
        assembly::AssemblyAccumulator conductivity_;
        std::optional<assembly::AssemblyAccumulator> transient_;
        Matrix convection_;
        Matrix spatial_;
        Vector<double> load_;
        std::optional<Vector<double>> previous_;
        double timeStep_ = 0;
        std::vector<std::uint64_t> dofs_;
        std::vector<double> prescribed_;
        CudaBuffer<unsigned char> mask_;
        CudaBuffer<double> densePrescribed_;
        CudaBuffer<std::byte> statusScratch_;
        CudaBuffer<thermal::MaterialElementSummary> statusSummary_{1};
        Vector<double> full_;
        Vector<double> free_;
        emberfield::execution::BlasHandle blas_;
        std::optional<operators::SpmvResources<double, assembly::Index>> spmv_;
        bool ready_ = false;

        Impl(std::shared_ptr<const assembly::AssemblyPlan> inputPlan, std::size_t cells, const Matrix& fixedConvection,
             const Vector<double>& fixedLoad, std::span<const std::uint64_t> fixedDofs,
             std::span<const double> fixedValues, std::optional<CandidateHistory> history) :
            plan_(std::move(inputPlan)), cellCount_(cells),
            execution_(std::make_shared<assembly::detail::DeviceAssemblyPlan>(plan_)), conductivity_(plan_, execution_),
            convection_(fixedConvection), spatial_(conductivity_.matrix()), load_(fixedLoad),
            dofs_(fixedDofs.begin(), fixedDofs.end()), prescribed_(fixedValues.begin(), fixedValues.end()),
            full_(plan_->dofCount()), free_(plan_->dofCount()) {
            const auto n = plan_->dofCount();
            const auto dev = spatial_.rowOffsets().deviceId();
            if (cellCount_ == 0 || cellCount_ > plan_->stencils().size() || dofs_.size() != prescribed_.size()) {
                throw std::invalid_argument("变物性候选的体单元范围或约束长度错误");
            }
            validateSystemValues(convection_, load_);
            device::require(convection_.values(), dev);
            algorithms::thermal::requireMatchingPatterns(spatial_, convection_);
            std::vector<unsigned char> hostMask(n, 0);
            std::vector<double> hostPrescribed(n, 0);
            for (std::size_t i = 0; i < dofs_.size(); ++i) {
                const auto row = dofs_[i];
                if (row >= n || (i && row <= dofs_[i - 1]) || !std::isfinite(prescribed_[i]) || prescribed_[i] < 0) {
                    throw std::invalid_argument("规定温度编号或数值非法");
                }
                hostMask[row] = 1;
                hostPrescribed[row] = prescribed_[i];
            }
            mask_ = CudaBuffer<unsigned char>(hostMask);
            densePrescribed_ = CudaBuffer<double>(hostPrescribed);
            if (history) {
                if (!std::isfinite(history->timeStep_) || history->timeStep_ <= 0 || history->previous_.size() != n) {
                    throw std::invalid_argument("变物性瞬态历史或实际步长非法");
                }
                device::require(history->previous_.values(), dev);
                validateTemperatureState(history->previous_, {}, {});
                previous_.emplace(history->previous_);
                timeStep_ = history->timeStep_;
                transient_.emplace(plan_, execution_);
            }
            spmv_.emplace(spatial_);
        }
    };

    CandidateAssembly::CandidateAssembly(std::shared_ptr<const assembly::AssemblyPlan> plan, std::size_t cellCount,
                                         const Matrix& convection, const Vector<double>& load,
                                         std::span<const std::uint64_t> dofs, std::span<const double> prescribed,
                                         std::optional<CandidateHistory> history) :
        impl_(std::make_unique<Impl>(std::move(plan), cellCount, convection, load, dofs, prescribed, history)) {}

    CandidateAssembly::~CandidateAssembly() noexcept = default;

    thermal::CandidateResidual CandidateAssembly::evaluate(std::span<const CandidateElementBatch> batches,
                                                           const Vector<double>& temperature) {
        EMBERFIELD_NVTX_SCOPE("emberfield::systems::CandidateAssembly::evaluate");
        auto& s = *impl_;
        s.ready_ = false;
        const auto dev = s.spatial_.rowOffsets().deviceId();
        const bool transient = s.transient_.has_value();
        device::require(temperature.values(), dev);
        if (temperature.size() != s.full_.size()) {
            throw std::invalid_argument("候选温度与装配自由度数不一致");
        }

        std::size_t nextCell = 0;
        double enthalpyError = 0;
        for (const auto& batch : batches) {
            const auto count = batch.status_.size();
            if (!count || batch.firstCell_ != nextCell || count > s.cellCount_ - nextCell ||
                transient != (batch.capacity_ != nullptr) || transient != (batch.storage_ != nullptr)) {
                throw std::invalid_argument("变物性单元批次必须按顺序覆盖体单元并匹配分析类型");
            }
            device::require(batch.status_, dev);
            const auto summary =
                operators::element::summarizeMaterialElements(batch.status_, s.statusScratch_, s.statusSummary_);
            if (summary.failedCell_ != std::numeric_limits<std::size_t>::max()) {
                throw CandidateAssemblyError(nextCell + summary.failedCell_, summary.failure_);
            }
            nextCell += count;
            if (transient) {
                enthalpyError += summary.enthalpyError_;
            }
        }
        if (nextCell != s.cellCount_) {
            throw std::invalid_argument("变物性单元批次未覆盖全部体单元");
        }
        if (!std::isfinite(enthalpyError) || enthalpyError < 0) {
            throw std::overflow_error("全域焓差误差估计不可表示");
        }

        s.conductivity_.reset();
        if (transient) {
            s.transient_->reset();
        }
        for (const auto& batch : batches) {
            const auto count = batch.status_.size();
            s.conductivity_.addMatrix(batch.firstCell_, count, batch.conductivity_);
            if (transient) {
                s.transient_->addMatrix(batch.firstCell_, count, *batch.capacity_);
                s.transient_->addVector(batch.firstCell_, count, *batch.storage_);
            }
        }
        algorithms::thermal::combineCandidateSpatial(s.conductivity_.matrix(), s.convection_, s.spatial_);
        operators::IterationOperations<double, assembly::Index> operations(s.blas_.borrow(s.spmv_->view()));
        const auto result = algorithms::thermal::evaluateCandidateResidual(
            operations, temperature, s.load_, transient ? &s.transient_->load() : nullptr, s.timeStep_, enthalpyError,
            s.mask_.deviceData(), s.densePrescribed_.deviceData(), s.full_, s.free_);
        s.ready_ = true;
        return result;
    }

    LinearSystem CandidateAssembly::buildFrozenSystem() const {
        const auto& s = *impl_;
        if (!s.ready_) {
            throw std::logic_error("尚无已装配的变物性候选");
        }
        const auto system = s.transient_
            ? buildBackwardEulerSystem(s.spatial_, s.transient_->matrix(), s.load_, *s.previous_, s.timeStep_)
            : buildSteadySystem(s.spatial_, s.load_);
        return applyDirichlet(system, s.dofs_, s.prescribed_);
    }

    const Vector<double>& CandidateAssembly::residual() const {
        if (!impl_->ready_) {
            throw std::logic_error("尚无已验证的变物性候选残差");
        }
        return impl_->full_;
    }
} // namespace emberfield::systems
