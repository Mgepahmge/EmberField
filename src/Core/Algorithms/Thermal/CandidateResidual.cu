/**
 * @file src/Core/Algorithms/Thermal/CandidateResidual.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组合候选空间矩阵并计算真实残差判定量。
 */
#include <Core/Algorithms/Thermal/CandidateResidual.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <cmath>

namespace emberfield::algorithms::thermal {
    void combineCandidateSpatial(const CsrMatrix<double, std::int64_t>& conductivity,
                                 const CsrMatrix<double, std::int64_t>& convection,
                                 CsrMatrix<double, std::int64_t>& spatial) {
        device::ErrorFlag flag;
        operators::system::combineSpatial(spatial.nonZeroCount(), conductivity.deviceValues(),
                                          convection.deviceValues(), spatial.deviceValues(), flag.data());
        flag.verify();
    }

    emberfield::thermal::CandidateResidual evaluateCandidateResidual(
        operators::IterationOperations<double, std::int64_t>& operations, const Vector<double>& temperature,
        const Vector<double>& load, const Vector<double>* storage, double timeStep, double enthalpyError,
        const unsigned char* mask, const double* prescribed, Vector<double>& full, Vector<double>& free) {
        operations.multiply(temperature, full);
        device::ErrorFlag flag;
        operators::system::candidateResidual(full.size(), temperature.deviceData(), load.deviceData(),
                                             storage ? storage->deviceData() : nullptr, timeStep, mask, prescribed,
                                             full.deviceData(), free.deviceData(), flag.data());
        flag.verify();
        const double norm = operations.norm(free);
        const double error = storage ? enthalpyError / timeStep : 0;
        if (!std::isfinite(norm) || !std::isfinite(error) || error < 0) {
            throw std::overflow_error("候选步真实残差或焓差功率误差不可表示");
        }
        return {norm, error};
    }
} // namespace emberfield::algorithms::thermal
