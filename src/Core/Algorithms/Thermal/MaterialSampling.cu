/**
 * @file src/Core/Algorithms/Thermal/MaterialSampling.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组织主机批量插值和材料取样。
 *
 * @details 先验证数组形状，再按输入顺序调用单点原语。各点独立返回诊断。
 */
#include <Core/Algorithms/Thermal/MaterialSampling.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>
#include <stdexcept>

namespace emberfield::algorithms::thermal {
    using namespace emberfield::thermal;

    void interpolateMaterialTemperatures(std::span<const TemperatureSample> points,
                                         std::span<const double> nodalTemperatures,
                                         std::span<PointTemperature> results) {
        if (points.size() != results.size()) {
            throw std::invalid_argument("积分点插值描述与输出长度不一致");
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            results[i] = operators::thermal::interpolateMaterialTemperature(points[i], nodalTemperatures.data(),
                                                                            nodalTemperatures.size());
        }
    }

    void sampleMaterialPoints(std::span<const MaterialSamplingLaw> laws, std::span<const std::size_t> materials,
                              std::span<const PointTemperature> candidate, std::span<const PointTemperature> previous,
                              double absoluteTolerance, std::span<MaterialPointSample> results) {
        if (materials.size() != candidate.size() || results.size() != candidate.size() ||
            (!previous.empty() && previous.size() != candidate.size())) {
            throw std::invalid_argument("物性取样的积分点数组长度不一致");
        }
        for (std::size_t i = 0; i < candidate.size(); ++i) {
            results[i] =
                operators::thermal::sampleMaterialPoint(laws.data(), laws.size(), materials[i], candidate[i],
                                                        previous.empty() ? nullptr : &previous[i], absoluteTolerance);
        }
    }
} // namespace emberfield::algorithms::thermal
