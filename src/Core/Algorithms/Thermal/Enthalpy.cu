/**
 * @file src/Core/Algorithms/Thermal/Enthalpy.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供焓差计算的主机入口。
 */
#include <Core/Algorithms/Thermal/Enthalpy.cuh>
#include <Core/Operators/Thermal/Enthalpy.cuh>

namespace emberfield::algorithms::thermal {
    emberfield::thermal::EnthalpyResult integrateEnthalpy(const emberfield::thermal::HeatCapacityLaw& law,
                                                          const emberfield::thermal::EnthalpyInput& input) {
        return operators::thermal::integrateEnthalpy(law, input);
    }
} // namespace emberfield::algorithms::thermal
