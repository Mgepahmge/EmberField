/** @file ThermalFields.cuh @brief 设备计算实现。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::kernels::fields {
    using namespace thermal;
    /** @brief 一线程一传感器的gather/重心插值。 */
    __global__ void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature,
                                      double* out) {
        const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        double value = 0;
        for (unsigned a = 0; a < samples[i].count_; ++a) {
            value += samples[i].weights_[a] * temperature[samples[i].dofs_[a]];
        }
        out[i] = value;
    }

    /** @brief 重建一批单元；各线程拥有一个单元。 */
    __global__ void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out) {
        const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        const auto& c = cells[i];
        P1CellValue v{};
        v.minimum_ = INFINITY;
        v.maximum_ = -INFINITY;
        for (unsigned a = 0; a <= c.dimension_; ++a) {
            const double x = t[c.dofs_[a]];
            v.minimum_ = fmin(v.minimum_, x);
            v.maximum_ = fmax(v.maximum_, x);
            v.integral_ += x * c.volume_ / (c.dimension_ + 1);
            for (unsigned k = 0; k < 3; ++k) {
                v.gradient_[k] += x * c.gradients_[a * 3 + k];
            }
        }
        v.energy_ = v.integral_ * c.capacity_;
        out[i] = v;
    }

    /** @brief 逐单元Fourier运算。 */
    __global__ void fluxKernel(const double* g, const double* k, std::size_t n, double* q) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) {
            for (int j = 0; j < 3; ++j) {
                q[i * 3 + j] = -k[i] * g[i * 3 + j];
            }
        }
    }

    /** @brief 逐侧求值预积分功率。 */
    __global__ void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        double v = s[i].constant_;
        for (unsigned a = 0; a < s[i].count_; ++a) {
            v += s[i].weights_[a] * t[s[i].dofs_[a]];
        }
        p[i] = v;
    }

    /** @brief 分块共享内存归约，每块写一个独立部分和。 */
    __global__ void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial) {
        __shared__ double cache[256];
        double value = 0;
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            value += x[ids ? ids[i] : i];
        }
        cache[threadIdx.x] = value;
        __syncthreads();
        for (unsigned s = 128; s; s /= 2) {
            if (threadIdx.x < s) {
                cache[threadIdx.x] += cache[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            partial[blockIdx.x] = cache[0];
        }
    }

    /** @brief 一个线程块以网格步进归约有界区域批。 */
    __global__ void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n,
                                 RegionStatistics* result) {
        __shared__ RegionStatistics shared[256];
        RegionStatistics s{INFINITY, -INFINITY, 0, 0, 0};
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
            s.minimum_ = fmin(s.minimum_, values[i].minimum_);
            s.maximum_ = fmax(s.maximum_, values[i].maximum_);
            s.integral_ += values[i].integral_;
            s.energy_ += values[i].energy_;
            s.volume_ += volumes[i];
        }
        shared[threadIdx.x] = s;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (threadIdx.x < stride) {
                auto& a = shared[threadIdx.x];
                const auto& b = shared[threadIdx.x + stride];
                a.minimum_ = fmin(a.minimum_, b.minimum_);
                a.maximum_ = fmax(a.maximum_, b.maximum_);
                a.integral_ += b.integral_;
                a.energy_ += b.energy_;
                a.volume_ += b.volume_;
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            *result = shared[0];
        }
    }

    /** @brief 在设备验证中间值并求Fourier，保持原两阶段表达式。
     * @param cells 样本。@param values 中间量。@param n 批长。@param flux 是否生成热流。
     * @param bad 错误标志。@pre 设备数组有效。@note 无。
     * @code checkCellValues<<<grid,256>>>(cells,values,n,true,bad); @endcode */
    __global__ void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux,
                                    int* bad) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        auto& v = values[i];
        if (!isfinite(v.minimum_) || !isfinite(v.maximum_) || !isfinite(v.integral_) || !isfinite(v.energy_)) {
            atomicExch(bad, 1);
        }
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(v.gradient_[k])) {
                atomicExch(bad, 1);
            }
            if (flux) {
                v.flux_[k] = -cells[i].conductivity_ * v.gradient_[k];
                if (!isfinite(v.flux_[k])) {
                    atomicExch(bad, 1);
                }
            }
        }
    }

    /** @brief 直接消费设备单元值和样本体积，保持旧归约树。 */
    __global__ void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                                       RegionStatistics* result) {
        __shared__ RegionStatistics shared[256];
        RegionStatistics s{INFINITY, -INFINITY, 0, 0, 0};
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
            s.minimum_ = fmin(s.minimum_, values[i].minimum_);
            s.maximum_ = fmax(s.maximum_, values[i].maximum_);
            s.integral_ += values[i].integral_;
            s.energy_ += values[i].energy_;
            s.volume_ += cells[i].volume_;
        }
        shared[threadIdx.x] = s;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (threadIdx.x < stride) {
                auto& a = shared[threadIdx.x];
                const auto& b = shared[threadIdx.x + stride];
                a.minimum_ = fmin(a.minimum_, b.minimum_);
                a.maximum_ = fmax(a.maximum_, b.maximum_);
                a.integral_ += b.integral_;
                a.energy_ += b.energy_;
                a.volume_ += b.volume_;
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            *result = shared[0];
        }
    }
} // namespace emberfield::kernels::fields
