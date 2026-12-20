/**
 * @file src/Core/Operators/Reduction/ThermalFields.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中管理计算核启动方式，不拥有缓冲区。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::fields
 * @brief 计算温度场及热量诊断所需的设备数据。
 */

#include <Core/Kernel/Reduction/ThermalFields.cuh>
#include <Core/Operators/Reduction/ThermalFields.cuh>
#include <algorithm>

namespace emberfield::operators::fields {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }
    } // namespace

    using namespace thermal;

    void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature, double* out) {
        if (n == 0) {
            return;
        }
        kernels::fields::interpolateKernel<<<grid(n), 256>>>(samples, n, temperature, out);
    }

    void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out) {
        if (n == 0) {
            return;
        }
        kernels::fields::gradientKernel<<<grid(n), 256>>>(cells, n, t, out);
    }

    void fluxKernel(const double* g, const double* k, std::size_t n, double* q) {
        if (n == 0) {
            return;
        }
        kernels::fields::fluxKernel<<<grid(n), 256>>>(g, k, n, q);
    }

    void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p) {
        if (n == 0) {
            return;
        }
        kernels::fields::boundaryKernel<<<grid(n), 256>>>(s, n, t, p);
    }

    void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial,
                   std::size_t partialCount) {
        if (n == 0) {
            return;
        }
        kernels::fields::sumKernel<<<static_cast<unsigned>(partialCount), 256>>>(x, ids, n, partial);
    }

    void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n, RegionStatistics* result) {
        if (n == 0) {
            return;
        }
        kernels::fields::regionKernel<<<1, 256>>>(values, volumes, n, result);
    }

    void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux, int* bad) {
        if (n == 0) {
            return;
        }
        kernels::fields::checkCellValues<<<grid(n), 256>>>(cells, values, n, flux, bad);
    }

    void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                            RegionStatistics* result) {
        if (n == 0) {
            return;
        }
        kernels::fields::regionDeviceKernel<<<1, 256>>>(values, cells, n, result);
    }

} // namespace emberfield::operators::fields
