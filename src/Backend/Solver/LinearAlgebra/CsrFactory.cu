/**
 * @file src/Backend/Solver/LinearAlgebra/CsrFactory.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 验证 GPU 生成的 CSR 缓冲区，避免全量主机往返。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#include <Backend/Solver/LinearAlgebra/CsrFactory.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/StorageValidation.cuh>
namespace emberfield::detail {
    void validateDeviceCsr(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets,
                           const void* indices, bool wide, int device) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::detail::validateDeviceCsr", emberfield::NvtxColor::SkyBlue);
        linalg::detail::OperationScope scope(device);
        CudaBuffer<int> bad(1);
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) {
                throw CudaError(status, "CSR validation");
            }
        };
        check(cudaMemset(bad.data(), 0, sizeof(int)));
        operators::storage::validate(rows, columns, count, offsets, indices, wide, bad.data());
        check(cudaGetLastError());
        int result{};
        check(cudaMemcpy(&result, bad.data(), sizeof(int), cudaMemcpyDeviceToHost));
        if (result) {
            throw std::invalid_argument("Invalid device CSR structure");
        }
    }
} // namespace emberfield::detail
