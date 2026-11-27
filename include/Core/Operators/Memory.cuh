/** @file Memory.cuh @brief 借用设备区域的同步填零和复制原语。 */
#pragma once
#include <Core/DataStructure/Storage/Memory.cuh>
namespace emberfield::operators {
    /** @brief 同步复制设备字节。@param destination 可写目标。@param source 只读来源。@param bytes 字节数。
     * @pre 当前设备可访问且区域不交叠。@note 无；CUDA失败抛CudaError。
     * @code copyDevice(dst,src,bytes); @endcode */
    inline void copyDevice(void* destination, const void* source, std::size_t bytes) {
        auto status = cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) {
            throw CudaError(status, "copyDevice");
        }
    }
    /** @brief 填零借用区域。@param destination 目标。@param bytes 字节数。
     * @pre 当前设备可写目标区域。@note 无；CUDA失败抛CudaError。
     * @code zeroDevice(dst,bytes); @endcode */
    inline void zeroDevice(void* destination, std::size_t bytes) {
        auto status = cudaMemset(destination, 0, bytes);
        if (status != cudaSuccess) {
            throw CudaError(status, "zeroDevice");
        }
    }
} // namespace emberfield::operators
