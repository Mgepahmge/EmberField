/**
 * @file src/Core/Operators/Assembly/ThermalElement.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中管理计算核启动方式，不拥有缓冲区。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::element
 * @brief 计算热单元矩阵和载荷所需的批量积分。
 */

#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Kernel/Assembly/ThermalElement.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <algorithm>
#include <array>
#include <cub/device/device_reduce.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <limits>
#include <stdexcept>

namespace emberfield::operators::element {
    using namespace thermal;

    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>(1 + (n - 1) / 128, 65535)); }

    } // namespace

    void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op, const double* weights,
                       const double* values, const double* gradients, const double* coefficient, const double* ambient,
                       const double* scales, double* matrices, double* loads, int* errors) {
        if (count == 0) {
            return;
        }
        kernels::element::elementKernel<<<grid(count), 128>>>(count, n, qCount, d, op, weights, values, gradients,
                                                              coefficient, ambient, scales, matrices, loads, errors);
    }

    void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out, int* errors) {
        if (count == 0) {
            return;
        }
        kernels::element::addKernel<<<grid(count), 128>>>(count, n, a, b, out, errors);
    }

    std::size_t firstInvalidMaterialPoint(std::span<const MaterialPointSample> samples, bool transient) {
        return kernels::element::firstInvalidMaterialPoint(samples.data(), samples.size(), transient);
    }

    void integrateMaterialElementsBatch(const MaterialElementBatchView& batch, const MaterialElementBatchOutput& out) {
        if (batch.count_ == 0) {
            return;
        }
        const bool transient = out.capacity_ != nullptr;
        if (transient != (out.storage_ != nullptr) || (batch.dimension_ != 2 && batch.dimension_ != 3) ||
            batch.dofs_ != batch.dimension_ + 1 || batch.points_ == 0 || batch.degree_ < (transient ? 2u : 1u) ||
            !batch.weights_ || !batch.gradients_ || !batch.scales_ || !batch.samples_ ||
            (transient && !batch.values_) || !out.conductivity_ || !out.status_) {
            throw std::invalid_argument("物性单元积分的设备批次形状或缓冲区非法");
        }
        const auto limit = std::numeric_limits<std::size_t>::max();
        const auto stride = batch.dofs_ * batch.dimension_;
        if (batch.count_ > limit / (batch.dofs_ * batch.dofs_) || batch.count_ > limit / stride / batch.points_) {
            throw std::invalid_argument("物性单元积分的设备批次索引超限");
        }
        kernels::element::materialElementKernel<<<grid(batch.count_), 128>>>(batch, out);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }

    MaterialElementSummary summarizeMaterialElements(const CudaBuffer<MaterialElementStatus>& statuses,
                                                     CudaBuffer<std::byte>& scratch,
                                                     CudaBuffer<MaterialElementSummary>& summary) {
        using kernels::element::MaterialStatusAt;
        using kernels::element::MergeMaterialStatus;
        const MaterialElementSummary initial{kernels::element::noFailedCell, {}, 0};
        if (statuses.empty()) {
            return initial;
        }
        if (statuses.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) || summary.size() != 1) {
            throw std::invalid_argument("物性单元批状态数量或归约缓冲错误");
        }
        const auto deviceId = statuses.deviceId();
        device::require(statuses, deviceId);
        device::require(scratch, deviceId);
        device::require(summary, deviceId);
        using Index = cub::CountingInputIterator<int>;
        const cub::TransformInputIterator<MaterialElementSummary, MaterialStatusAt, Index> input(
            Index(0), MaterialStatusAt{statuses.deviceData()});
        const auto count = static_cast<int>(statuses.size());
        std::size_t bytes = 0;
        device::check(cub::DeviceReduce::Reduce(nullptr, bytes, input, summary.deviceData(), count,
                                                MergeMaterialStatus{}, initial));
        if (scratch.size() < bytes) {
            scratch = CudaBuffer<std::byte>(bytes);
        }
        device::check(cub::DeviceReduce::Reduce(scratch.deviceData(), bytes, input, summary.deviceData(), count,
                                                MergeMaterialStatus{}, initial));
        std::array<MaterialElementSummary, 1> host{};
        summary.copyToHost(host);
        return host.front();
    }

} // namespace emberfield::operators::element
