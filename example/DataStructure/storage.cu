#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/DenseMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>

#include <array>
#include <iostream>


namespace {


    __global__ void scaleValues(double* values, std::size_t count, double scale) {
        const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (index < count) {
            values[index] *= scale;
        }
    }


    void checkCuda(cudaError_t result, const char* operation) {
        if (result != cudaSuccess) {
            throw emberfield::CudaError(result, operation);
        }
    }
} // namespace


int main() {
    using namespace emberfield;
    try {
        const std::array<double, 4> input{1, 2, 3, 4};
        const std::array<double, 4> expected{2, 4, 6, 8};
        const std::array<MemoryStrategy, 3> strategies{GlobalMemory{}, MappedMemory{}, ManagedMemory{}};
        for (const auto& strategy : strategies) {
            Vector<double> vector(input, strategy);
            scaleValues<<<1, 32>>>(vector.deviceData(), vector.size(), 2.0);
            checkCuda(cudaGetLastError(), "scaleValues launch");
            checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
            std::array<double, 4> result{};
            vector.copyToHost(result);
            if (result != expected) {
                throw std::runtime_error("Kernel result mismatch");
            }
            std::cout << "Kernel access verified for memory type " << static_cast<int>(vector.memoryType()) << '\n';
        }
        DenseMatrix<double> dense(2, 2, PinnedMemory{});
        dense.copyFromHost(input);
        if (dense.at(1, 0) != 3) {
            throw std::runtime_error("Dense layout mismatch");
        }
        const std::array<int, 3> offsets{0, 1, 2};
        const std::array<int, 2> columns{0, 1};
        const std::array<double, 2> entries{2, 3};
        CsrMatrix<double> sparse(2, 2, offsets, columns, entries, PinnedMemory{});
        sparse.changeMemoryType(GlobalMemory{});
        std::array<double, 2> result{};
        sparse.values().copyToHost(result);
        if (result != entries) {
            throw std::runtime_error("CSR conversion mismatch");
        }
        std::cout << "Dense and CSR matrix storage verified\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
