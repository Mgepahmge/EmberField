/**
 * @file src/Core/Operators/Thermal/MaterialSampling.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 调用共享物性原语并启动对应的设备批次。
 *
 * @details 入口在当前设备上使用默认流，同步后将输出留在调用方的设备存储。
 */
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Kernel/Thermal/MaterialSampling.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>
#include <algorithm>

namespace emberfield::operators::thermal {
    using namespace emberfield::thermal;

    namespace {
        namespace sampling = emberfield::thermal::detail;

        constexpr unsigned threads = 128;

        unsigned materialSamplingBlocks(std::size_t count) {
            return static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
        }
    } // namespace

    PointTemperature interpolateMaterialTemperature(const TemperatureSample& point, const double* nodalTemperatures,
                                                    std::size_t nodeCount) {
        return sampling::interpolateMaterialTemperature(point, nodalTemperatures, nodeCount);
    }

    MaterialPointSample sampleMaterialPoint(const MaterialSamplingLaw* laws, std::size_t lawCount, std::size_t material,
                                            PointTemperature candidate, const PointTemperature* previous,
                                            double absoluteTolerance) {
        return sampling::sampleMaterialPoint(laws, lawCount, material, candidate, previous, absoluteTolerance);
    }

    void interpolateMaterialTemperaturesBatch(const TemperatureSample* points, const double* nodalTemperatures,
                                              std::size_t nodeCount, PointTemperature* results, std::size_t count) {
        if (count == 0) {
            return;
        }
        sampling::interpolateMaterialTemperaturesKernel<<<materialSamplingBlocks(count), threads>>>(
            points, nodalTemperatures, nodeCount, results, count);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }

    void sampleMaterialPointsBatch(const MaterialSamplingLaw* laws, std::size_t lawCount, const std::size_t* materials,
                                   const PointTemperature* candidate, const PointTemperature* previous,
                                   double absoluteTolerance, MaterialPointSample* results, std::size_t count) {
        if (count == 0) {
            return;
        }
        sampling::sampleMaterialPointsKernel<<<materialSamplingBlocks(count), threads>>>(
            laws, lawCount, materials, candidate, previous, absoluteTolerance, results, count);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }
} // namespace emberfield::operators::thermal
