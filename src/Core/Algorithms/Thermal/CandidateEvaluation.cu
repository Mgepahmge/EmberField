/**
 * @file src/Core/Algorithms/Thermal/CandidateEvaluation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 串接设备物性取样与单元积分。
 */
#include <Core/Algorithms/Thermal/CandidateEvaluation.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>

namespace emberfield::algorithms::thermal {
    using namespace emberfield::thermal;

    void evaluateMaterialElementBatch(const TemperatureSample* points, const std::size_t* materials,
                                      const MaterialSamplingLaw* laws, std::size_t lawCount, const double* nodes,
                                      std::size_t nodeCount, const PointTemperature* history, double tolerance,
                                      PointTemperature* temperatures, MaterialPointSample* samples,
                                      const MaterialElementBatchView& batch, const MaterialElementBatchOutput& output) {
        const auto count = batch.count_ * batch.points_;
        operators::thermal::interpolateMaterialTemperaturesBatch(points, nodes, nodeCount, temperatures, count);
        operators::thermal::sampleMaterialPointsBatch(laws, lawCount, materials, temperatures, history, tolerance,
                                                      samples, count);
        operators::element::integrateMaterialElementsBatch(batch, output);
    }
} // namespace emberfield::algorithms::thermal
