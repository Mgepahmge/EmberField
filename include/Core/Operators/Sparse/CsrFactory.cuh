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
         * @brief 校验设备CSR索引。
         * @param[in] rows 行。
         * @param[in] columns 列。
         * @param[in] count 非零数。
         * @param[in] offsets 偏移。
         * @param[in] indices 列号。
         * @param[in] wide 宽索引。
         * @param[in] device 设备。
         * @pre 已验证缓冲区形状和归属。
         * @note 无，错误CudaError或invalid_argument。
         * @code
         * validateDeviceCsr(n,n,nz,rp,ci,false,device);
         * @endcode
         */
        void validateDeviceCsr(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets,
                               const void* indices, bool wide, int device);
    } // namespace detail
    /*!
     * @brief 验证并接管同设备global缓冲区，允许重复、无序和显式零。
     * @tparam T 存储元素。
     * @tparam I CSR索引。
     * @param[in] rows 行。
     * @param[in] columns 列。
     * @param[in] offsets 行偏移所有权。
     * @param[in] indices 列号所有权。
     * @param[in] values 数值所有权。
     * @pre 无并发设备写入；不要求数值有限。
     * @return 拥有CSR，验证失败不移动输入。
     * @throws std::invalid_argument 形状、设备、策略或索引非法。
     * @throws std::length_error 容量越界。
     * @throws CudaError 设备分配或执行失败。
     * @code
     * auto a=makeDeviceCsr(n,n,std::move(rp),std::move(ci),std::move(v));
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
