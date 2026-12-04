/**
 * @file include/Core/Operators/Utilities.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供数学库尺寸检查、设备选择和向量清零原语。
 *
 * @details librarySize 在进入库调用前校验 32 位计数范围。两个 zero
 * 入口按实数类型换算清零字节数，分别等待指定流和默认流完成。设备作用域类型从 Core 执行资源层引入。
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
     * @brief 将元素数转换为数学库接受的 int 计数。
     *
     * @details 使用 std::in_range 校验表示范围，零长度原样转换，超过上限的规模在提交库调用前报告。
     *
     * @param[in] count 待转换的元素数。
     * @return 与输入数值相同的 int 计数。
     * @throws std::length_error count 超过 int 上限。
     */
    inline int librarySize(std::size_t count) {
        if (!std::in_range<int>(count)) {
            throw std::length_error("Operation exceeds 32-bit library interface range");
        }
        return static_cast<int>(count);
    }
    /*!
     * @brief 在指定流上清零设备实数数组并等待完成。
     *
     * @details 空数组直接返回。非空时先将元素数与 sizeof(T) 相乘并检查字节数是否溢出，再用 cudaMemsetAsync
     * 提交逐字节清零。成功提交后同步同一个流，调用者可以在正常返回后消费清零结果。
     *
     * @tparam T 满足 linalg::Scalar 的实数类型。
     * @param[out] pointer 可写设备指针，非空数组时须有效。
     * @param[in] count 要清零的元素数。
     * @param[in] stream 执行流，默认使用 CUDA 默认流。
     * @pre 设备及地址与 stream 相容。
     * @throws std::length_error 字节数乘积不可表示。
     * @throws CudaError 清零或流同步失败。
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
     * @brief 在默认流上清零设备实数输出。
     *
     * @details 空数组直接返回。对非空数组，核对元素数换算为字节后的范围，调用
     * cudaMemset，并同步默认流。常用于构造空乘积或清除本次运算的预分配结果。
     *
     * @tparam T 满足 Scalar 的实数类型。
     * @param[out] pointer 可写设备指针，非空数组时须有效。
     * @param[in] count 要清零的元素数。
     * @pre 目标地址属于当前设备。
     * @throws std::length_error 字节数乘积不可表示。
     * @throws CudaError 清零或默认流同步失败。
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
