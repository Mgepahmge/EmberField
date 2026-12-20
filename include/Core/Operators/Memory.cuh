/**
 * @file include/Core/Operators/Memory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供受控的内存复制操作。
 *
 * @details 设备间字节复制和设备清零直接使用调用方提供的地址及长度。调用层管理存储生命周期和依赖顺序，CUDA
 * 调用失败以异常报告。
 */
#pragma once
#include <Core/DataStructure/Storage/Memory.cuh>

namespace emberfield::operators {
    /*!
     * @brief 在设备区域之间复制指定数量的字节。
     *
     * @details 以 cudaMemcpyDeviceToDevice 复制，源与目标的布局及字节数由调用者决定。该入口使用 CUDA 的同步 API
     * 形式。纯设备间复制可能在设备传输完成前返回主机，后续使用由调用者依 CUDA 默认流次序或显式同步安排。
     *
     * @param[out] destination 容纳 bytes 字节的目标设备区域。
     * @param[in] source 可读取 bytes 字节的源设备区域。
     * @param[in] bytes 复制的字节数。
     * @pre 设备地址满足 CUDA 设备间复制要求，两个区间互不重叠。
     * @throws CudaError CUDA 复制调用返回错误。
     */
    inline void copyDevice(void* destination, const void* source, std::size_t bytes) {
        auto status = cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) {
            throw CudaError(status, "copyDevice");
        }
    }

    /*!
     * @brief 将借用的设备区域按字节填零。
     *
     * @details 向 cudaMemset
     * 提交零值及字节数。适用于数值缓冲区及设备状态字的初始化。调用返回后，使用同一执行序列消费该区域，跨流访问需建立相应依赖。
     *
     * @param[out] destination 可写的设备区域。
     * @param[in] bytes 要覆盖的字节数。
     * @pre 当前设备具备目标区域的写入权限。
     * @throws CudaError CUDA 清零调用返回错误。
     */
    inline void zeroDevice(void* destination, std::size_t bytes) {
        auto status = cudaMemset(destination, 0, bytes);
        if (status != cudaSuccess) {
            throw CudaError(status, "zeroDevice");
        }
    }
} // namespace emberfield::operators
