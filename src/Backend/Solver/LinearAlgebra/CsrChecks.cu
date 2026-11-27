/**
 * @file src/Backend/Solver/LinearAlgebra/CsrChecks.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 规范CSR结构和有限数值的同步设备检查，不保存可变输入缓存。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#include <Backend/Solver/LinearAlgebra/Backend.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/Checks.cuh>
#include "../../../Core/DataStructure/Execution/DeviceChecks.cuh"
/**
 * @brief CSR规范结构和有限值的设备检查。 */
namespace emberfield::linalg::detail {
    namespace {} // namespace
    template <CsrIndex I>
    bool canonicalPattern(std::size_t rows, const I* offsets, const I* columns) {
        EMBERFIELD_NVTX_SCOPE("emberfield::linalg::detail::canonicalPattern");
        if (!rows) {
            return true;
        }
        CudaBuffer<int> bad(1);
        device::check(cudaMemset(bad.deviceData(), 0, sizeof(int)));
        operators::checks::ordered(rows, offsets, columns, bad.deviceData());
        device::check(cudaGetLastError());
        int result{};
        device::check(cudaMemcpy(&result, bad.deviceData(), sizeof(int), cudaMemcpyDeviceToHost));
        return result == 0;
    }
    template <Scalar T>
    bool finiteValues(std::size_t count, const T* values) {
        EMBERFIELD_NVTX_SCOPE("emberfield::linalg::detail::finiteValues");
        if (!count) {
            return true;
        }
        CudaBuffer<int> bad(1);
        device::check(cudaMemset(bad.deviceData(), 0, sizeof(int)));
        operators::checks::finiteKernel(count, values, bad.deviceData());
        device::check(cudaGetLastError());
        int result{};
        device::check(cudaMemcpy(&result, bad.deviceData(), sizeof(int), cudaMemcpyDeviceToHost));
        return result == 0;
    }
    template bool canonicalPattern<std::int32_t>(std::size_t, const std::int32_t*, const std::int32_t*);
    template bool canonicalPattern<std::int64_t>(std::size_t, const std::int64_t*, const std::int64_t*);
    template bool finiteValues<float>(std::size_t, const float*);
    template bool finiteValues<double>(std::size_t, const double*);
} // namespace emberfield::linalg::detail
