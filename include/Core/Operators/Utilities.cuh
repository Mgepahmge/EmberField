/**
 * @file include/Core/Operators/Utilities.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供数学库尺寸检查、设备选择和向量清零原语。
 *
 * @details 辅助函数把元素规模转换为库要求的 32
 * 位计数，并提供带设备或流约束的同步清零。计算接口可在调用前集中检查这些前置条件。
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

namespace emberfield::linalg::detail {
    /*!
     * @brief 将设备输出清零。
     * @tparam T 精度。
     * @param[in] pointer 设备地址。
     * @param[in] count 元素数。
     * @pre 地址有效且属于当前设备。
     * @note 无返回值。
     * @code
     * zero(pointer, 3);
     * @endcode
     */
    template <Scalar T>
    void zero(T* pointer, std::size_t count) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::zero", emberfield::NvtxColor::Cyan);
        if (count == 0) {
            return;
        }
        auto status = cudaMemset(pointer, 0, emberfield::detail::checkedProduct(count, sizeof(T)));
        if (status != cudaSuccess) {
            throw CudaError(status, "cudaMemset");
        }
        status = cudaStreamSynchronize(nullptr);
        if (status != cudaSuccess) {
            throw CudaError(status, "cudaStreamSynchronize");
        }
    }
} // namespace emberfield::linalg::detail
