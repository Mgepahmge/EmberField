/**
 * @file include/Core/Kernel/Reduction/ThermalFields.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 设备计算实现。
 *
 * @details 设备函数由对应 Operator 配置并启动，调用方按接口准备设备存储。
 */

/**
 * @namespace emberfield::kernels::fields
 * @brief 计算温度场及热量诊断所需的设备数据。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::kernels::fields {
    using namespace thermal;
    /*!
     * @brief 对每个传感器按自由度与权重插值温度。
     *
     * @param[in] samples 长度为 n 的设备采样描述。
     * @param[in] n 采样点数。
     * @param[in] temperature 按温度自由度编号存放的设备数组。
     * @param[out] out 长度为 n 的设备温度数组。
     * @pre 每个采样描述中的自由度索引须落在 temperature 中。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 按单元重建 P1 温度梯度、极值和体积分。
     *
     * @param[in] cells 长度为 n 的设备单元样本。
     * @param[in] n 批内单元数。
     * @param[in] t 自由度温度的设备数组。
     * @param[out] out 长度为 n 的设备单元值数组。
     * @pre 样本的维数、自由度索引和形函数梯度与温度空间一致。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 使用 Fourier 定律计算各单元的热通量密度。
     *
     * @param[in] g 长度为 3*n 的设备梯度，按单元连续存放三分量。
     * @param[in] k 长度为 n 的设备热导率。
     * @param[in] n 单元数。
     * @param[out] q 长度为 3*n 的设备热通量密度，分量布局与 g 相同。
     * @pre 各数组均可由当前设备访问，容量符合上述布局。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
    __global__ void fluxKernel(const double* g, const double* k, std::size_t n, double* q) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) {
            for (int j = 0; j < 3; ++j) {
                q[i * 3 + j] = -k[i] * g[i * 3 + j];
            }
        }
    }

    /*!
     * @brief 将预积分常数及温度贡献组合为逐侧功率。
     *
     * @param[in] s 长度为 n 的设备边界样本，包含常数、权重和自由度。
     * @param[in] n 边界样本数。
     * @param[in] t 全局温度自由度设备数组。
     * @param[out] p 长度为 n 的设备功率数组。
     * @pre 每个样本中的自由度索引有效。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 用共享内存在每个线程块内归约部分和。
     *
     * @param[in] x 源设备数值数组。
     * @param[in] ids 可空的设备索引数组。为空时顺序访问 x，否则读取 ids 中的 n 个索引。
     * @param[in] n 待累加的条目数。
     * @param[out] partial 设备输出，每个线程块写一个部分和。
     * @pre 每块使用 256 个线程，所有索引有效。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 把一批单元统计归约为区域极值、积分、储热量和体积。
     *
     * @param[in] values 长度为 n 的设备单元统计。
     * @param[in] volumes 长度为 n 的设备体积或面积权重。
     * @param[in] n 批内单元数。
     * @param[out] result 单个区域统计的设备输出。
     * @pre 使用单个 256 线程块。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 检查单元数值，并按需填入 Fourier 热流。
     *
     * @param[in] cells 长度为 n 的设备单元样本。
     * @param[in,out] values 长度为 n 的设备单元值。启用 flux 时更新其热流字段。
     * @param[in] n 批内单元数。
     * @param[in] flux 是否按样本的热导率生成热流。
     * @param[in,out] bad 调用方初始化的设备标志，发现非有限值时置为 1。
     * @pre 样本、数值和标志均可由当前设备访问。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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

    /*!
     * @brief 从设备样本直接读取权重并归约区域统计。
     *
     * @param[in] values 长度为 n 的设备单元值。
     * @param[in] cells 长度为 n 的设备单元样本，提供每个单元的体积权重。
     * @param[in] n 批内单元数。
     * @param[out] result 单个区域统计的设备输出。
     * @pre 使用单个 256 线程块。
     * @note 无返回值。输出须等设备工作完成后读取。
     */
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
