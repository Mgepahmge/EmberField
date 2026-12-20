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
     * @brief 将缓冲区的全部元素复制到独立的主机数组。
     *
     * @details 按源长度分配主机向量，再交由存储层复制。Global 存储执行设备到主机传输，
     * 主机可访问的存储策略通过主机内存复制。非空复制由存储层在缓冲区所属设备作用域内完成。
     * 空缓冲返回空数组，正常返回后可直接在主机读取结果。
     *
     * @tparam T 满足 BufferElement 的元素类型。
     * @param[in] buffer 待复制的源缓冲区。
     * @pre 调用方已完成对源数据的生产，复制期间保持源值稳定。
     * @return 拥有独立存储的主机向量。
     * @throws std::bad_alloc 主机结果分配失败。
     * @throws CudaError 设备作用域切换或传输失败。
     */
    template <BufferElement T>
    std::vector<T> hostCopy(const CudaBuffer<T>& buffer) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::hostCopy", emberfield::NvtxColor::Cyan);
        std::vector<T> values(buffer.size());
        buffer.copyToHost(values);
        return values;
    }

    /*!
     * @brief 在当前设备上创建源缓冲区的 Global 深拷贝。
     *
     * @details 先按元素数分配独立的目标缓冲，再由存储层按来源策略执行复制。
     * 非空源须属于当前设备，源可使用存储层支持的不同策略。目标采用默认的 Global 策略。
     * 调用方安排源生产及目标消费的依赖，跨流或主机消费时按需要等待传输完成。
     *
     * @tparam T 满足 BufferElement 的元素类型。
     * @param[in] buffer 待复制的源缓冲区。
     * @return 拥有独立 Global 存储的缓冲区，空源对应空结果。
     * @throws std::invalid_argument 非空源与新分配的目标属于不同设备。
     * @throws CudaError 设备分配、切换或传输失败。
     */
    template <BufferElement T>
    CudaBuffer<T> deviceCopy(const CudaBuffer<T>& buffer) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::deviceCopy", emberfield::NvtxColor::Cyan);
        CudaBuffer<T> result(buffer.size());
        result.copyDataFrom(buffer);
        return result;
    }

    /*!
     * @brief 将向量的值存储复制为独立的主机数组。
     * @tparam T 满足 BufferElement 的元素类型。
     * @param[in] vector 已完成生产的源向量。
     * @return 按原元素顺序排列的主机数组。
     * @throws std::bad_alloc 主机结果分配失败。
     * @throws CudaError 设备作用域切换或传输失败。
     */
    template <BufferElement T>
    std::vector<T> hostCopy(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::hostCopy", emberfield::NvtxColor::Cyan);
        return hostCopy(vector.values());
    }

    /*!
     * @brief 复制向量的值存储到当前设备上的独立 Global 缓冲区。
     * @tparam T 满足 BufferElement 的元素类型。
     * @param[in] vector 已完成生产的源向量。
     * @pre 非空向量须属于当前设备，消费方按传输依赖读取结果。
     * @return 按向量元素顺序保存数据的 Global 缓冲区。
     * @throws std::invalid_argument 非空向量与目标设备不一致。
     * @throws CudaError 设备分配、切换或传输失败。
     */
    template <BufferElement T>
    CudaBuffer<T> deviceCopy(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::deviceCopy", emberfield::NvtxColor::Cyan);
        return deviceCopy(vector.values());
    }
} // namespace emberfield::linalg::detail
