/**
 * @file include/Core/Operators/Memory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供受控的内存复制操作。
 *
 * @details 操作接收已知策略和设备位置的存储参数，根据来源及目标路由复制路径，调用层可据返回状态或异常处理设备问题。
 */
#pragma once
#include <Core/DataStructure/Storage/Memory.cuh>
namespace emberfield::operators {
    /*!
     * @brief 同步复制设备字节。
     * @param[in] destination 可写目标。
     * @param[in] source 只读来源。
     * @param[in] bytes 字节数。
     * @pre 当前设备可访问且区域不交叠。
     * @note 无；CUDA失败抛CudaError。
     * @code
     * copyDevice(dst,src,bytes);
     * @endcode
     */
    inline void copyDevice(void* destination, const void* source, std::size_t bytes) {
        auto status = cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) {
            throw CudaError(status, "copyDevice");
        }
    }
    /*!
     * @brief 填零借用区域。
     * @param[out] destination 目标。
     * @param[in] bytes 字节数。
     * @pre 当前设备可写目标区域。
     * @note 无；CUDA失败抛CudaError。
     * @code
     * zeroDevice(dst,bytes);
     * @endcode
     */
    inline void zeroDevice(void* destination, std::size_t bytes) {
        auto status = cudaMemset(destination, 0, bytes);
        if (status != cudaSuccess) {
            throw CudaError(status, "zeroDevice");
        }
    }
} // namespace emberfield::operators
