/**
 * @file include/Core/Operators/Utilities.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 数学库尺寸检查和同步清零，不持有执行资源。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::detail
 * @brief 封装库调用所需的内部辅助操作。
 */

#pragma once
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <limits>
#include <utility>
namespace emberfield::operators::detail {
    /*!
     * @brief 将元素数转换为 CUDA 数学库接口所需的 32 位整数。
     * @param[in] count 待转换的非负元素数。
     * @return 可直接传给相应数学库的元素数。
     * @throws std::length_error 元素数超出 int 的表示范围。
     * @code
     * auto n=librarySize(x.size());
     * @endcode
     */
    inline int librarySize(std::size_t count) {
        if (!std::in_range<int>(count)) {
            throw std::length_error("Operation exceeds 32-bit library interface range");
        }
        return static_cast<int>(count);
    }
    /*!
     * @brief 清零借用设备数组。
     * @tparam T 实数。
     * @param[out] pointer 输出。
     * @param[in] count 长度。
     * @param[in] stream 执行流。
     * @pre 当前设备正确，地址有效。
     * @note 无，CUDA失败抛CudaError。
     * @code
     * zero(p,n,nullptr);
     * @endcode
     */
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
