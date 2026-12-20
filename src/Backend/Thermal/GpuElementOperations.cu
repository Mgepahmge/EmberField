/**
 * @file src/Backend/Thermal/GpuElementOperations.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现复用设备积分表的大批量热算子及逐实体错误回传。
 *
 * @details 向算例层提供热传导计算接口及运行状态。
 */
#include <Core/Algorithms/Thermal/BatchIntegration.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include "GpuBatchAccess.cuh"

namespace emberfield::thermal {
    void detail::GpuBatchAccess::run(const GpuElementBatch& b, int op, std::span<const double> coefficient,
                                     std::span<const double> ambient, std::span<const double> scales,
                                     GpuLocalMatrixBatch* matrix, GpuLocalVectorBatch* vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::detail::GpuBatchAccess::run", emberfield::NvtxColor::Yellow);
        const auto errors = algorithms::thermal::integrateDeviceBatch(
            b.count_, static_cast<unsigned>(b.dofs_), static_cast<unsigned>(b.points_), b.dimension_, op,
            b.weights_.deviceData(), b.values_.deviceData(), b.gradients_.deviceData(), coefficient, ambient, scales,
            matrix ? matrix->values_.deviceData() : nullptr, vector ? vector->values_.deviceData() : nullptr);
        verify(b, errors);
    }

    GpuLocalVectorBatch detail::GpuBatchAccess::add(const GpuElementBatch& b, const GpuLocalVectorBatch& a,
                                                    const GpuLocalVectorBatch& c) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::detail::GpuBatchAccess::add", emberfield::NvtxColor::Yellow);
        same(b, a);
        same(b, c);
        auto result = vector(b);
        const auto errors =
            algorithms::thermal::addDeviceLoads(b.count_, static_cast<unsigned>(b.dofs_), a.values_.deviceData(),
                                                c.values_.deviceData(), result.values_.deviceData());
        verify(b, errors);
        return result;
    }

    GpuElementBatch uploadCellBatch(std::span<const fem::CellIntegrationData> t, GpuBatchLimits limits) {
        return detail::GpuBatchAccess::upload(t, limits);
    }

    GpuElementBatch uploadFacetBatch(std::span<const fem::FacetIntegrationData> t, GpuBatchLimits limits) {
        return detail::GpuBatchAccess::upload(t, limits);
    }

    std::vector<double> GpuLocalMatrixBatch::copyToHost() const {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::GpuLocalMatrixBatch::copyToHost",
                                    emberfield::NvtxColor::Yellow);
        std::vector<double> host(values_.size());
        values_.copyToHost(host);
        return host;
    }

    std::vector<double> GpuLocalVectorBatch::copyToHost() const {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::GpuLocalVectorBatch::copyToHost",
                                    emberfield::NvtxColor::Yellow);
        std::vector<double> host(values_.size());
        values_.copyToHost(host);
        return host;
    }

    GpuLocalMatrixBatch integrateConductivityBatch(const GpuElementBatch& b, std::span<const double> k,
                                                   std::span<const double> s) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::integrateConductivityBatch", emberfield::NvtxColor::Yellow);
        detail::GpuBatchAccess::validate(b, k, s, GpuBatchKind::Cell, 1, 2);
        auto r = detail::GpuBatchAccess::matrix(b);
        detail::GpuBatchAccess::run(b, 0, k, {}, s, &r, nullptr);
        return r;
    }

    GpuLocalMatrixBatch integrateCapacityBatch(const GpuElementBatch& b, std::span<const double> c,
                                               std::span<const double> s) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::integrateCapacityBatch", emberfield::NvtxColor::Yellow);
        detail::GpuBatchAccess::validate(b, c, s, GpuBatchKind::Cell, 2, 2);
        auto r = detail::GpuBatchAccess::matrix(b);
        detail::GpuBatchAccess::run(b, 1, c, {}, s, &r, nullptr);
        return r;
    }

    GpuLocalVectorBatch integrateVolumeSourceBatch(const GpuElementBatch& b, std::span<const double> q,
                                                   std::span<const double> s) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::integrateVolumeSourceBatch", emberfield::NvtxColor::Yellow);
        detail::GpuBatchAccess::validate(b, q, s, GpuBatchKind::Cell, 1, 0);
        auto r = detail::GpuBatchAccess::vector(b);
        detail::GpuBatchAccess::run(b, 2, q, {}, s, nullptr, &r);
        return r;
    }

    GpuLocalVectorBatch integrateOutwardFluxBatch(const GpuElementBatch& b, std::span<const double> g,
                                                  std::span<const double> s) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::integrateOutwardFluxBatch", emberfield::NvtxColor::Yellow);
        detail::GpuBatchAccess::validate(b, g, s, GpuBatchKind::Facet, 1, 0);
        auto r = detail::GpuBatchAccess::vector(b);
        detail::GpuBatchAccess::run(b, 3, g, {}, s, nullptr, &r);
        return r;
    }

    GpuConvectionBatch integrateConvectionBatch(const GpuElementBatch& b, std::span<const double> h,
                                                std::span<const double> t, std::span<const double> s) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::thermal::integrateConvectionBatch", emberfield::NvtxColor::Yellow);
        detail::GpuBatchAccess::validate(b, h, s, GpuBatchKind::Facet, 2, 1);
        detail::GpuBatchAccess::validate(b, t, s, GpuBatchKind::Facet, 2, 1);
        auto m = detail::GpuBatchAccess::matrix(b);
        auto f = detail::GpuBatchAccess::vector(b);
        detail::GpuBatchAccess::run(b, 4, h, t, s, &m, &f);
        return detail::GpuBatchAccess::convection(std::move(m), std::move(f));
    }

    GpuLocalVectorBatch addLocalVectorBatches(const GpuElementBatch& b, const GpuLocalVectorBatch& a,
                                              const GpuLocalVectorBatch& c) {
        return detail::GpuBatchAccess::add(b, a, c);
    }
} // namespace emberfield::thermal
