#include <Core/Algorithms/Thermal/BatchIntegration.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>

namespace emberfield::algorithms::thermal {
    namespace {
        std::vector<int> readBatchStatus(const CudaBuffer<int>& errors) {
            const auto status = cudaGetLastError();
            if (status != cudaSuccess) {
                throw CudaError(status, "thermal batch kernel");
            }
            std::vector<int> result(errors.size());
            errors.copyToHost(result);
            return result;
        }
    } // namespace

    std::vector<int> integrateDeviceBatch(std::size_t count, unsigned dofs, unsigned points, unsigned dimension,
                                          int operation, const double* weights, const double* values,
                                          const double* gradients, std::span<const double> coefficients,
                                          std::span<const double> ambient, std::span<const double> scales,
                                          double* matrices, double* loads) {
        CudaBuffer<double> c(coefficients), a(ambient), s(scales);
        CudaBuffer<int> errors(count);
        operators::element::elementKernel(count, dofs, points, dimension, operation, weights, values, gradients,
                                          c.deviceData(), a.deviceData(), s.deviceData(), matrices, loads,
                                          errors.deviceData());
        return readBatchStatus(errors);
    }

    std::vector<int> addDeviceLoads(std::size_t count, unsigned dofs, const double* left, const double* right,
                                    double* output) {
        CudaBuffer<int> errors(count);
        operators::element::addKernel(count, dofs, left, right, output, errors.deviceData());
        return readBatchStatus(errors);
    }
} // namespace emberfield::algorithms::thermal
