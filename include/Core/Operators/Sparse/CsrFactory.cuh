/**
 * @file include/Core/Operators/Sparse/CsrFactory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 校验并接管设备生成的 CSR 数组。
 *
 * @details 入口验证行数、列数、非零数、设备归属和缓冲长度，再在设备检查行偏移和索引。验证成功后移动底层资源进入新矩阵。
 */
#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>

namespace emberfield {
    namespace detail {
        /*!
         * @brief 在缓冲区所属设备同步验证 CSR 索引。
         *
         * @details 进入指定设备作用域，分配并清零一个临时状态字。按索引宽度派发检查，
         * 核对首尾偏移、逐行区间及列索引范围。检查启动后只回读一个整数。
         * 退出时由设备作用域负责恢复原设备。
         *
         * @param[in] rows 矩阵行数。
         * @param[in] columns 矩阵列数。
         * @param[in] count 存储条目数，可由实际索引类型表示。
         * @param[in] offsets 至少包含 rows+1 项的设备偏移。
         * @param[in] indices 至少包含 count 项的设备列号。
         * @param[in] wide 为真时使用 64 位索引，否则使用 32 位索引。
         * @param[in] device 输入所属 CUDA 设备。
         * @pre 已验证输入缓冲区的容量、布局和设备归属。
         * @throws std::invalid_argument 首尾偏移、行区间或列索引无效。
         * @throws CudaError 设备选择、分配、启动或状态回读失败。
         */
        void validateDeviceCsr(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets,
                               const void* indices, bool wide, int device);
    } // namespace detail

    /*!
     * @brief 校验并接管设备生成的 CSR 缓冲区。
     *
     * @details 构造结果直接采用调用者准备的设备存储，结构校验只回读一个状态字。
     *
     * @par 形状和设备校验
     * 检查行列数及条目数可用 I 表示，且 rows+1 不溢出。
     * 偏移长度必须等于 rows+1，列和值长度一致。三个缓冲都使用 Global 存储，
     * 非空列和值须与偏移位于同一设备。随后在偏移所属设备核对零基首尾偏移、
     * 逐行区间和列范围。空行、无序列、重复列与显式零均可通过结构检查。
     * 需要有限系数或有序唯一列的算子另有相应的输入检查。
     *
     * @par 所有权转移
     * 全部检查通过后才移动三个缓冲，并设置结果形状。检查抛出异常时，
     * 传入的右值引用仍持有原缓冲。调用者在检查和接管期间保持设备数据稳定。
     *
     * @par 接管后的使用
     * 例如矩形矩阵包含一行无条目时，对应两个偏移可以相等。
     * 仅靠本入口构造出的矩阵仍允许单行出现重复列或乱序列。
     * 若后续算子要求严格递增且唯一的列索引，应先走规范化流程。
     * 接管成功后，读写结果通过返回矩阵的存储接口进行。
     *
     * @tparam T 满足 BufferElement 的系数类型。
     * @tparam I 满足 CsrIndex 的结构索引类型。
     * @param[in] rows 矩阵行数。
     * @param[in] columns 矩阵列数。
     * @param[in,out] offsets 设备偏移，成功时移交所有权。
     * @param[in,out] indices 设备列号，成功时移交所有权。
     * @param[in,out] values 设备数值，成功时移交所有权。
     * @pre 数组生产已完成，期间无并发写入。
     * @return 拥有三组设备存储的 CSR 矩阵。
     * @throws std::length_error 形状、条目数或偏移长度超出表示范围。
     * @throws std::invalid_argument 缓冲形状、存储或索引不合法。
     * @throws CudaError 设备校验失败。
     *
     * @code{.cpp}
     * auto matrix = makeDeviceCsr(rows, columns, std::move(offsets), std::move(indices), std::move(values));
     * const auto stored = matrix.nonZeroCount();
     * @endcode
     */
    template <BufferElement T, CsrIndex I>
    CsrMatrix<T, I> makeDeviceCsr(std::size_t rows, std::size_t columns, CudaBuffer<I>&& offsets,
                                  CudaBuffer<I>&& indices, CudaBuffer<T>&& values) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::CsrMatrix::fromBuffers", emberfield::NvtxColor::SkyBlue);
        if (!std::in_range<I>(rows) || !std::in_range<I>(columns) || !std::in_range<I>(values.size()) ||
            rows == std::numeric_limits<std::size_t>::max()) {
            throw std::length_error("CSR dimensions exceed index range");
        }
        if (offsets.size() != rows + 1 || indices.size() != values.size() ||
            offsets.memoryType() != MemoryType::Global || indices.memoryType() != MemoryType::Global ||
            values.memoryType() != MemoryType::Global ||
            (!indices.empty() && offsets.deviceId() != indices.deviceId()) ||
            (!values.empty() && offsets.deviceId() != values.deviceId())) {
            throw std::invalid_argument("Invalid CSR device buffers");
        }
        detail::validateDeviceCsr(rows, columns, values.size(), offsets.deviceData(), indices.deviceData(),
                                  sizeof(I) == 8, offsets.deviceId());
        CsrMatrix<T, I> result;
        result.rowCount_ = rows;
        result.columnCount_ = columns;
        result.rowOffsets_ = std::move(offsets);
        result.columnIndices_ = std::move(indices);
        result.values_ = std::move(values);
        return result;
    }
} // namespace emberfield
