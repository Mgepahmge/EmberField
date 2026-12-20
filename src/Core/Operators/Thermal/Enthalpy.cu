/**
 * @file src/Core/Operators/Thermal/Enthalpy.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动主机与设备共用的焓差求积原语。
 */
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Kernel/Thermal/Enthalpy.cuh>
#include <Core/Operators/Thermal/Enthalpy.cuh>
#include <algorithm>

namespace emberfield::operators::thermal {
    emberfield::thermal::EnthalpyResult integrateEnthalpy(const emberfield::thermal::HeatCapacityLaw& law,
                                                          const emberfield::thermal::EnthalpyInput& input) {
        return emberfield::thermal::detail::computeEnthalpy(law, input);
    }

    void integrateEnthalpyBatch(const emberfield::thermal::HeatCapacityLaw* laws,
                                const emberfield::thermal::EnthalpyInput* inputs,
                                emberfield::thermal::EnthalpyResult* results, std::size_t count) {
        if (count == 0) {
            return;
        }
        constexpr unsigned threads = 128;
        const auto blocks = std::min<std::size_t>(1 + (count - 1) / threads, 65535);
        emberfield::thermal::integrateEnthalpyKernel<<<static_cast<unsigned>(blocks), threads>>>(laws, inputs, results,
                                                                                                 count);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }
} // namespace emberfield::operators::thermal
