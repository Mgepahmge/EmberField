/**
 * @file src/Core/Algorithms/Solver/AmgWorkspaceBuffer.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为 AMG 层次准备提供可增长设备缓冲。
 *
 * @details 内部缓冲按工作规模预留容量，供排序、归约及匹配多阶段复用。层次结束后随工作区释放。
 */
#pragma once
#include <Core/DataStructure/Storage/CudaBuffer.cuh>

namespace emberfield::algorithms::multigrid::hierarchy_detail {
    template <BufferElement T>
    struct WorkspaceBuffer {
        CudaBuffer<T> buffer_; //!< 工作存储及其生命周期。

        /*!
         * @brief 分配容量。
         * @param[in] n 容量。
         * @pre 当前设备有效。
         * @note 无返回值。
         * @code
         * WorkspaceBuffer<int>
         * b(4);
         * @endcode
         */
        explicit WorkspaceBuffer(size_t n = 0) : buffer_(n) {}

        /*!
         * @brief 按需增长。
         * @param[in] n 所需容量。
         * @pre 无异步访问。
         * @note 无返回值。
         * @code
         * b.reserve(8);
         * @endcode
         */
        void reserve(size_t n) {
            if (n > buffer_.size()) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::WorkspaceBuffer::grow",
                                            emberfield::NvtxColor::Magenta);
                buffer_ = CudaBuffer<T>(n);
            }
        }

        /**
         * @brief 获取设备地址，无参数、无额外约束。
         * @return 地址。
         * @code
         * b.data();
         * @endcode
         */
        T* data() { return buffer_.data(); }

        /**
         * @brief 获取只读地址，无参数、无额外约束。
         * @return 地址。
         * @code
         * b.data();
         * @endcode
         */
        const T* data() const { return buffer_.data(); }

        /**
         * @brief 查询容量字节数，无参数、无额外约束。
         * @return 字节数。
         * @code
         * b.bytes();
         * @endcode
         */
        size_t bytes() const { return buffer_.sizeBytes(); }
    };
} // namespace emberfield::algorithms::multigrid::hierarchy_detail
