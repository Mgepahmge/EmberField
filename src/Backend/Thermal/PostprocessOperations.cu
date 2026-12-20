/**
 * @file src/Backend/Thermal/PostprocessOperations.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 有界批次的CUDA场重建和积分，不包含求解流程或文件操作。
 *
 * @details 向算例层提供热传导计算接口及运行状态。
 */

/**
 * @namespace emberfield::thermal
 * @brief 提供热单元计算和后处理所需的积分操作。
 */

#include <Backend/Thermal/PostprocessOperations.cuh>
#include <Core/Algorithms/Thermal/Postprocess.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <limits>

namespace emberfield::thermal {
    using algorithms::thermal::postprocess_detail::device;
    using algorithms::thermal::postprocess_detail::finite;

    std::vector<P1CellValue> evaluateP1Gradient(std::span<const P1CellSample> cells, const Vector<double>& t) {
        return algorithms::thermal::evaluateP1Gradient(cells, t);
    }

    std::vector<std::array<double, 3>> applyFourierLaw(std::span<const std::array<double, 3>> g,
                                                       std::span<const double> k) {
        return algorithms::thermal::applyFourierLaw(g, k);
    }

    std::vector<double> integrateBoundaryPowerBatch(std::span<const BoundaryPowerSample> s, const Vector<double>& t) {
        return algorithms::thermal::integrateBoundaryPowerBatch(s, t);
    }

    double sumValues(const Vector<double>& x, std::span<const std::uint64_t> selected) {
        return algorithms::thermal::sumValues(x, selected);
    }

    RegionStatistics reduceRegion(std::span<const P1CellValue> values, std::span<const double> volumes) {
        return algorithms::thermal::reduceRegion(values, volumes);
    }

    std::vector<double> interpolateTemperature(std::span<const TemperatureSample> samples,
                                               const Vector<double>& temperature) {
        return algorithms::thermal::interpolateTemperature(samples, temperature);
    }

    namespace detail {
        /**
         * @brief 固定样本和批工作区；设备缓存受构造预算限制。
         * @code
         * Impl work(samples,capacity,cacheBytes);
         * @endcode
         */
        struct P1PostprocessWorkspace::Impl {
            std::span<const P1CellSample> samples_; //!< 借用不可变CPU样本。
            std::size_t capacity_; //!< 最大批长度。
            int device_; //!< 所属设备。
            CudaBuffer<P1CellSample> resident_; //!< 可选全量静态样本，不足预算时为空。
            CudaBuffer<P1CellSample> input_; //!< 有界流式输入。
            CudaBuffer<P1CellValue> values_; //!< 设备中间结果。
            CudaBuffer<RegionStatistics> statistics_; //!< 单个统计结果。
            CudaBuffer<int> status_; //!< 每批重置状态。

            /*!
             * @brief 建立有界资源。
             * @param[in] samples 来源。
             * @param[in] capacity 批长。
             * @param[in] cacheBytes 常驻预算。
             * @pre 当前设备可用。
             * @note 无。
             * @code
             * Impl work(samples,capacity,cacheBytes);
             * @endcode
             */
            Impl(std::span<const P1CellSample> samples, std::size_t capacity, std::size_t cacheBytes) :
                samples_(samples), capacity_(capacity), input_(capacity), values_(capacity), statistics_(1),
                status_(1) {
                auto code = cudaGetDevice(&device_);
                if (code != cudaSuccess) {
                    throw CudaError(code, "postprocess workspace");
                }
                // 静态输入不满足预算时继续使用批流式，不改变原批长度。
                if (!samples.empty() && samples.size() <= cacheBytes / sizeof(P1CellSample)) {
                    resident_ = CudaBuffer<P1CellSample>(samples);
                }
            }

            /*!
             * @brief 准备并验证本批，结果留在设备。
             * @param[in] first 起点。
             * @param[in] count 长度。
             * @param[in] t 温度。
             * @param[in] flux 是否计算热流。
             * @pre 串行调用。
             * @return 本批设备样本指针。
             * @code
             * auto c=run(first,count,t,false);
             * @endcode
             */
            const P1CellSample* run(std::size_t first, std::size_t count, const Vector<double>& t, bool flux) {
                device(t);
                if (t.deviceId() != device_ || !count || count > capacity_ || first > samples_.size() ||
                    count > samples_.size() - first) {
                    throw std::invalid_argument("P1 workspace batch/device mismatch");
                }
                const auto cells = samples_.subspan(first, count);
                for (const auto& c : cells) {
                    if ((c.dimension_ != 2 && c.dimension_ != 3) || !(c.volume_ > 0) || !std::isfinite(c.volume_)) {
                        throw std::invalid_argument("非法P1单元");
                    }
                    for (unsigned a = 0; a <= c.dimension_; ++a) {
                        if (c.dofs_[a] >= t.size()) {
                            throw std::invalid_argument("P1 DOF越界");
                        }
                    }
                    for (double x : c.gradients_) {
                        finite(x);
                    }
                    if (flux && !(finite(c.conductivity_) > 0)) {
                        throw std::invalid_argument("导热率必须为正");
                    }
                }
                const P1CellSample* input;
                if (!resident_.empty()) {
                    input = resident_.deviceData() + first;
                }
                else {
                    auto code =
                        cudaMemcpy(input_.deviceData(), cells.data(), cells.size_bytes(), cudaMemcpyHostToDevice);
                    if (code != cudaSuccess) {
                        throw CudaError(code, "postprocess streaming upload");
                    }
                    input = input_.deviceData();
                }
                algorithms::thermal::evaluateP1Device(input, count, t.deviceData(), flux, values_.deviceData(),
                                                      status_.deviceData());
                return input;
            }
        };

        P1PostprocessWorkspace::P1PostprocessWorkspace(std::span<const P1CellSample> cells, std::size_t capacity,
                                                       std::size_t cacheBytes) {
            if (!capacity) {
                throw std::invalid_argument("P1 batch capacity must be positive");
            }
            impl_ = std::make_unique<Impl>(cells, capacity, cacheBytes);
        }

        P1PostprocessWorkspace::~P1PostprocessWorkspace() noexcept = default;

        std::vector<P1CellValue> P1PostprocessWorkspace::fields(std::size_t first, std::size_t count,
                                                                const Vector<double>& t) {
            EMBERFIELD_NVTX_SCOPE("emberfield::thermal::P1PostprocessWorkspace::fields");
            impl_->run(first, count, t, true);
            std::vector<P1CellValue> result(count);
            auto code = cudaMemcpy(result.data(), impl_->values_.deviceData(), count * sizeof(P1CellValue),
                                   cudaMemcpyDeviceToHost);
            if (code != cudaSuccess) {
                throw CudaError(code, "postprocess field download");
            }
            return result;
        }

        RegionStatistics P1PostprocessWorkspace::region(std::size_t first, std::size_t count, const Vector<double>& t) {
            EMBERFIELD_NVTX_SCOPE("emberfield::thermal::P1PostprocessWorkspace::region");
            const auto* input = impl_->run(first, count, t, false);
            return algorithms::thermal::reduceP1Device(impl_->values_.deviceData(), input, count,
                                                       impl_->statistics_.deviceData());
        }
    } // namespace detail
} // namespace emberfield::thermal
