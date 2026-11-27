/**
 * @file include/Core/Operators/Memory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用设备区域的同步填零和复制原语。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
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
