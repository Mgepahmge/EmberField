/**
 * @file include/Core/Kernel/Thermal/MaterialSampling.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在主机和设备上共享积分点插值与材料取样逻辑。
 *
 * @details 插值与取样独立启动，以便跨候选迭代复用旧步温度。每个线程独立处理
 * 自己分配到的点，使用相同的表达式解释器及焓差规则。稳态路径在材料 kernel
 * 中只执行导热率求值，瞬态才进入所选容量表示的焓差计算。
 */
#pragma once
#include <Core/DataStructure/Thermal/MaterialSampling.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <Core/Kernel/Thermal/Enthalpy.cuh>
#include <cfloat>

#ifdef __CUDACC__
#define EMBERFIELD_MATERIAL_HD __host__ __device__
#else
#define EMBERFIELD_MATERIAL_HD
#endif

namespace emberfield::thermal::detail {
    /*!
     * @brief 按有限元基函数值从节点恢复一个积分点的温度。
     *
     * @details 在索引读取前检查范围，同时检查基函数非负有限且和接近 1。
     * 输入可使用 P1 三角形或四面体的重心权重。顺序累加权重及乘积，
     * 读取到非有限温度即返回 nonFinite。全部有效项处理完毕后检查权重和，
     * 容许偏差为 128 倍双精度机器精度，再检查插值结果是否有限。
     *
     * @param[in] point 自由度和无量纲插值权重。
     * @param[in] nodalTemperatures 同一地址空间内的全局节点温度，单位 K。
     * @param[in] nodeCount 节点温度数组长度。
     * @return 温度值与逐点插值状态。
     */
    EMBERFIELD_MATERIAL_HD inline PointTemperature interpolateMaterialTemperature(const TemperatureSample& point,
                                                                                  const double* nodalTemperatures,
                                                                                  std::size_t nodeCount) {
        if (point.count_ == 0 || point.count_ > 4) {
            return {0, PointTemperatureStatus::invalidStencil};
        }
        double sum = 0;
        double temperature = 0;
        for (unsigned i = 0; i < point.count_; ++i) {
            const auto dof = point.dofs_[i];
            const auto weight = point.weights_[i];
            if (dof >= nodeCount || !expression::finite(weight) || weight < 0) {
                return {0, PointTemperatureStatus::invalidStencil};
            }
            const auto value = nodalTemperatures[dof];
            if (!expression::finite(value)) {
                return {0, PointTemperatureStatus::nonFinite};
            }
            sum += weight;
            temperature += weight * value;
        }
        if (::fabs(sum - 1) > 128 * DBL_EPSILON) {
            return {0, PointTemperatureStatus::invalidStencil};
        }
        return expression::finite(temperature) ? PointTemperature{temperature, PointTemperatureStatus::ok}
                                               : PointTemperature{0, PointTemperatureStatus::nonFinite};
    }

    /*!
     * @brief 对一个积分点计算导热率以及可选的焓差与有效体积热容。
     *
     * @details 先核对材料索引和所请求的温度，再检查候选温度的导热率。
     * previous 为空时立即完成稳态样本，不读取 capacity_。previous 非空时，
     * 以旧步缓存与候选温度作为焓差求积端点，capacityRepresentation_ 只选择
     * C_v(T) 或 rho*c_p(T) 之一。诊断保留失败字段及底层状态，调用方按空间
     * 积分点下标辨识来源。
     *
     * @param[in] laws 材料表，底层程序位于执行端可读的地址空间。
     * @param[in] lawCount 材料数量。
     * @param[in] material 积分点的材料下标。
     * @param[in] candidate 候选温度缓存。
     * @param[in] previous 旧步温度缓存，空指针表示稳态，非空表示瞬态。
     * @param[in] absoluteTolerance 单点焓差绝对误差预算，单位 J/m³。
     * @return 点样本。仅当 failedField_ 为 none 时使用物性数值。
     */
    EMBERFIELD_MATERIAL_HD inline MaterialPointSample
    sampleMaterialPoint(const MaterialSamplingLaw* laws, std::size_t lawCount, std::size_t material,
                        PointTemperature candidate, const PointTemperature* previous, double absoluteTolerance) {
        MaterialPointSample result{};
        if (material >= lawCount) {
            result.failedField_ = MaterialSampleField::material;
            return result;
        }
        if (candidate.status_ != PointTemperatureStatus::ok || !expression::finite(candidate.value_)) {
            result.failedField_ = MaterialSampleField::candidateTemperature;
            result.temperatureStatus_ =
                candidate.status_ == PointTemperatureStatus::ok ? PointTemperatureStatus::nonFinite : candidate.status_;
            return result;
        }
        result.temperature_ = candidate.value_;
        if (previous && (previous->status_ != PointTemperatureStatus::ok || !expression::finite(previous->value_))) {
            result.failedField_ = MaterialSampleField::previousTemperature;
            result.temperatureStatus_ =
                previous->status_ == PointTemperatureStatus::ok ? PointTemperatureStatus::nonFinite : previous->status_;
            return result;
        }

        const auto& law = laws[material];
        const auto& k = law.conductivity_;
        result.failedField_ = MaterialSampleField::conductivity;
        if (!expression::finite(k.minimumTemperature_) || !expression::finite(k.maximumTemperature_) ||
            k.minimumTemperature_ < 0 || k.minimumTemperature_ >= k.maximumTemperature_) {
            result.conductivityStatus_ = ConductivitySampleStatus::invalidRange;
            return result;
        }
        if (candidate.value_ < k.minimumTemperature_ || candidate.value_ > k.maximumTemperature_) {
            result.conductivityStatus_ = ConductivitySampleStatus::temperatureOutOfRange;
            return result;
        }
        const auto conductivity = expression::evaluate(k.program_, candidate.value_);
        if (conductivity.status != expression::Status::ok || !expression::finite(conductivity.value)) {
            result.conductivityStatus_ = ConductivitySampleStatus::expressionError;
            return result;
        }
        if (conductivity.value <= 0) {
            result.conductivityStatus_ = ConductivitySampleStatus::nonPositive;
            return result;
        }

        if (previous) {
            auto capacity = law.capacity_;
            const bool specific = law.capacityRepresentation_ == CapacityRepresentation::specific;
            if (!specific) {
                capacity.scale = 1;
            }
            result.enthalpy_ = computeEnthalpy(capacity, {previous->value_, candidate.value_, absoluteTolerance});
            if (result.enthalpy_.status != EnthalpyStatus::ok) {
                result.failedField_ =
                    specific ? MaterialSampleField::specificHeat : MaterialSampleField::volumetricHeatCapacity;
                return result;
            }
        }
        result.conductivity_ = conductivity.value;
        result.failedField_ = MaterialSampleField::none;
        return result;
    }

#ifdef __CUDACC__
    /*!
     * @brief 在设备上生成能够独立复用的积分点温度缓存。
     * @param[in] points 插值描述。
     * @param[in] nodalTemperatures 当前节点温度。
     * @param[in] nodeCount 节点温度数组长度。
     * @param[out] results 温度缓存及逐点状态。
     * @param[in] count 积分点数量。
     */
    static __global__ void interpolateMaterialTemperaturesKernel(const TemperatureSample* points,
                                                                 const double* nodalTemperatures, std::size_t nodeCount,
                                                                 PointTemperature* results, std::size_t count) {
        const auto first = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const auto stride = std::size_t(gridDim.x) * blockDim.x;
        for (auto i = first; i < count; i += stride) {
            results[i] = interpolateMaterialTemperature(points[i], nodalTemperatures, nodeCount);
        }
    }

    /*!
     * @brief 按网格步幅并行计算导热率和瞬态蓄热样本。
     * @param[in] laws 共享设备材料表。
     * @param[in] lawCount 材料表长度。
     * @param[in] materials 逐点材料下标。
     * @param[in] candidate 候选温度缓存。
     * @param[in] previous 旧步温度缓存，稳态为空。
     * @param[in] absoluteTolerance 单点焓差绝对误差预算。
     * @param[out] results 逐点物性和诊断。
     * @param[in] count 积分点数量。
     */
    static __global__ void sampleMaterialPointsKernel(const MaterialSamplingLaw* laws, std::size_t lawCount,
                                                      const std::size_t* materials, const PointTemperature* candidate,
                                                      const PointTemperature* previous, double absoluteTolerance,
                                                      MaterialPointSample* results, std::size_t count) {
        const auto first = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const auto stride = std::size_t(gridDim.x) * blockDim.x;
        for (auto i = first; i < count; i += stride) {
            results[i] = sampleMaterialPoint(laws, lawCount, materials[i], candidate[i],
                                             previous ? previous + i : nullptr, absoluteTolerance);
        }
    }
#endif
} // namespace emberfield::thermal::detail

#undef EMBERFIELD_MATERIAL_HD
