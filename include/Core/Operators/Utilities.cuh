/** @file Utilities.cuh @brief 数学库尺寸检查和同步清零，不持有执行资源。 */
#pragma once
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <limits>
#include <utility>
namespace emberfield::operators::detail {
    /** @brief 检查库的32位尺寸。@param count 元素数。@pre 无。
     * @note int尺寸，超界抛length_error。@code auto n=librarySize(x.size()); @endcode */
    inline int librarySize(std::size_t count) {
        if (!std::in_range<int>(count)) {
            throw std::length_error("Operation exceeds 32-bit library interface range");
        }
        return static_cast<int>(count);
    }
    /** @brief 清零借用设备数组。@tparam T 实数。@param pointer 输出。@param count 长度。
     * @param stream 执行流。@pre 当前设备正确，地址有效。@note 无，CUDA失败抛CudaError。
     * @code zero(p,n,nullptr); @endcode */
    template <linalg::Scalar T>
    void zero(T* pointer, std::size_t count, cudaStream_t stream = nullptr) {
        if (!count) {
            return;
        }
        auto code = cudaMemsetAsync(pointer, 0, emberfield::detail::checkedProduct(count, sizeof(T)), stream);
        if (code != cudaSuccess) {
            throw CudaError(code, "cudaMemsetAsync");
        }
        code = cudaStreamSynchronize(stream);
        if (code != cudaSuccess) {
            throw CudaError(code, "cudaStreamSynchronize");
        }
    }
    using linalg::detail::OperationScope;
} // namespace emberfield::operators::detail
