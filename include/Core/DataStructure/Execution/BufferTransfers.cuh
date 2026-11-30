/**
 * @file include/Core/DataStructure/Execution/BufferTransfers.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供设备缓冲区和向量的主机或设备深复制。
 *
 * @details
 * 下载结果由宿主向量独立拥有，设备复制生成全局存储并从来源复制值。调用方分别根据现有设备和操作完成状态选择对应方向。
 */
#pragma once
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <vector>

namespace emberfield::linalg::detail {
    /*!
     * @brief 下载存储数据。
     * @tparam T 元素类型。
     * @param[in] buffer 来源。
     * @pre 外部操作已同步。
     * @return 主机数组。
     * @code
     * auto values = hostCopy(buffer);
     * @endcode
     */
    template <BufferElement T>
    std::vector<T> hostCopy(const CudaBuffer<T>& buffer) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::hostCopy", emberfield::NvtxColor::Cyan);
        std::vector<T> values(buffer.size());
        buffer.copyToHost(values);
        return values;
    }
    /*!
     * @brief 创建 global 深拷贝。
     * @tparam T 元素类型。
     * @param[in] buffer 来源。
     * @pre 当前设备为所属设备。
     * @return 设备缓冲区。
     * @code
     * auto copy = deviceCopy(buffer);
     * @endcode
     */
    template <BufferElement T>
    CudaBuffer<T> deviceCopy(const CudaBuffer<T>& buffer) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::deviceCopy", emberfield::NvtxColor::Cyan);
        CudaBuffer<T> result(buffer.size());
        result.copyDataFrom(buffer);
        return result;
    }
    /*!
     * @brief 显式下载向量的内部存储。
     * @tparam T 元素类型。
     * @param[in] vector 来源。
     * @pre 外部访问已同步。
     * @return 主机数组。
     * @code
     * auto host = hostCopy(x);
     * @endcode
     */
    template <BufferElement T>
    std::vector<T> hostCopy(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::hostCopy", emberfield::NvtxColor::Cyan);
        return hostCopy(vector.values());
    }
    /*!
     * @brief 显式复制向量的内部存储至 global。
     * @tparam T 元素类型。
     * @param[in] vector 来源。
     * @pre 当前设备为所属设备。
     * @return 设备缓冲区。
     * @code
     * auto copy = deviceCopy(x);
     * @endcode
     */
    template <BufferElement T>
    CudaBuffer<T> deviceCopy(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::deviceCopy", emberfield::NvtxColor::Cyan);
        return deviceCopy(vector.values());
    }
} // namespace emberfield::linalg::detail
