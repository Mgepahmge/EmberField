/**
 * @file include/Core/DataStructure/Storage/CsrMatrix.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义独占 CSR 结构与系数存储的稀疏矩阵。
 *
 * @details CsrMatrix 将形状与三个缓冲区共同管理。主机构造逐项校验结构，设备工厂验证后接管已有缓冲区。
 */
#pragma once

#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>

#include <cstdint>
#include <limits>

namespace emberfield {
    /// 限定 CSR 索引为 32 位或 64 位有符号整数。
    template <class T>
    concept CsrIndex = std::signed_integral<T> && (sizeof(T) == 4 || sizeof(T) == 8);

    /**
     * @class emberfield::CsrMatrix
     * @brief 拥有零基压缩稀疏行布局的形状、结构与数值。
     *
     * @details 行 r 的条目位于 [rowOffsets[r], rowOffsets[r + 1])。每个位置的列索引与数值成对，
     * 空行由相等的相邻偏移表示。结构化构造总是保留 rows + 1 个行偏移，末项等于存储条目数。
     * 允许未排序列、重复列和显式零，nonZeroCount() 统计实际存储条目。需要有序且无重复结构的操作
     * 通过相应的规范化入口获取独立快照，并使用与该快照匹配的执行计划。
     *
     * @par 构造与更新
     * 主机输入构造先验证结构，再复制三个数组。设备全局缓冲区可由 makeDeviceCsr() 验证后移入，
     * 供设备侧已生成的 CSR 结果使用。行偏移与列索引通过只读缓冲区接口访问。数值可用主机复制或
     * 可写设备地址独立更新，更新数组应沿用原有条目顺序。
     *
     * @par 设备和生命周期
     * 三组缓冲区采用同一策略，非空分配关联同一设备。默认构造与移动后的来源为 0 × 0 空对象，
     * 此时也没有行偏移分配。深复制分别复制结构和数值。迁移策略时三个缓冲区一并提交，
     * 成功后重新借用地址，并重新绑定依赖旧地址的描述符。释放存储前须结束对它的异步访问。
     *
     * @tparam T 满足 BufferElement 的系数类型。
     * @tparam Index 32 位或 64 位有符号索引，默认 std::int32_t。
     *
     * @par 使用示例
     * 构造一个含空行的矩阵，在同一稀疏结构上更新系数，再导出数值。
     * @code{.cpp}
     * #include <Core/DataStructure/Storage/CsrMatrix.cuh>
     * #include <array>
     *
     * std::array<double, 3> replaceCsrCoefficients() {
     *     const std::array<std::int32_t, 4> offsets{0, 2, 2, 3};
     *     const std::array<std::int32_t, 3> columns{0, 2, 1};
     *     const std::array entries{4.0, -1.0, 5.0};
     *     emberfield::CsrMatrix<double> matrix(3, 3, offsets, columns, entries);
     *
     *     const std::array updated{8.0, -2.0, 10.0};
     *     matrix.copyValuesFromHost(updated);
     *     std::array<double, 3> output{};
     *     matrix.values().copyToHost(output);
     *     return output;
     * }
     * @endcode
     */
    template <BufferElement T, CsrIndex Index = std::int32_t>
    class CsrMatrix {
    public:
        using ValueType = T; //!< 非零元素类型。
        /*!
         * @brief 构造无分配的 0 × 0 矩阵。
         */
        CsrMatrix() = default;
        template <BufferElement U, CsrIndex J>
        friend CsrMatrix<U, J> makeDeviceCsr(std::size_t, std::size_t, CudaBuffer<J>&&, CudaBuffer<J>&&,
                                             CudaBuffer<U>&&);

        /*!
         * @brief 验证主机 CSR 数据并复制到三个自有缓冲区。
         *
         * @details 验证维度、数组关系及各索引后，在当前设备按同一策略分配并复制结构和系数。
         * 输入可在构造返回后释放。任何后续分配或复制失败时，已获得的成员缓冲区由析构清理。
         *
         * @param[in] rows 矩阵逻辑行数。
         * @param[in] columns 矩阵逻辑列数。
         * @param[in] rowOffsets 长度为 rows + 1 的行偏移。
         * @param[in] columnIndices 与系数一一对应的零基列索引。
         * @param[in] values 按 CSR 条目排列的全部数值。
         * @param[in] strategy 三组存储采用的内存策略，默认 Global。
         * @throws std::length_error 维度或条目数超出索引类型，或所需长度与字节数无法表示。
         * @throws std::invalid_argument CSR 偏移、数组长度或列索引非法。
         * @throws CudaError 设备查询、分配或传输失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        CsrMatrix(std::size_t rows, std::size_t columns, std::span<const Index> rowOffsets,
                  std::span<const Index> columnIndices, std::span<const T> values,
                  MemoryStrategy strategy = GlobalMemory{}) : rowCount_(rows), columnCount_(columns) {
            validate(rows, columns, rowOffsets, columnIndices, values.size());
            rowOffsets_ = CudaBuffer<Index>(rowOffsets, strategy);
            columnIndices_ = CudaBuffer<Index>(columnIndices, strategy);
            values_ = CudaBuffer<T>(values, strategy);
        }

        /*!
         * @brief 在来源设备上深复制存储与策略。
         * @param[in] other 来源对象。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换、分配或复制失败。
         * @throws std::runtime_error 复制 Mapped 分配时所属设备不支持映射。
         */
        CsrMatrix(const CsrMatrix& other) = default;

        /*!
         * @brief 接管来源存储的所有权。
         * @param[in,out] other 来源对象，转移后恢复为默认空矩阵。
         */
        CsrMatrix(CsrMatrix&& other) noexcept { swap(other); }

        /*!
         * @brief 以来源副本替换当前存储。
         *
         * @details 先完整复制，再通过交换提交。分配或复制临时对象失败时，原内容仍可用。
         * 成功替换后应重新获取目标的地址或视图。自赋值直接返回。
         *
         * @param[in] other 来源对象。
         * @return 当前对象。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         * @throws std::runtime_error 需要建立 Mapped 分配且目标设备不支持映射。
         */
        CsrMatrix& operator=(const CsrMatrix& other) {
            if (this != &other) {
                CsrMatrix temporary(other);
                swap(temporary);
            }
            return *this;
        }

        /*!
         * @brief 接管来源并释放当前存储。
         * @param[in,out] other 所有权来源，自移动时保留当前内容。
         * @return 当前对象。
         * @pre 释放目标旧存储前，其外部异步访问已结束。
         */
        CsrMatrix& operator=(CsrMatrix&& other) noexcept {
            if (this != &other) {
                CsrMatrix temporary(std::move(other));
                swap(temporary);
            }
            return *this;
        }

        /*!
         * @brief 交换完整存储状态和所有权。
         * @param[in,out] other 参与交换的对象。
         * @note 已借出的地址随原分配转移到另一个所有者。
         */
        void swap(CsrMatrix& other) noexcept {
            std::swap(rowCount_, other.rowCount_);
            std::swap(columnCount_, other.columnCount_);
            rowOffsets_.swap(other.rowOffsets_);
            columnIndices_.swap(other.columnIndices_);
            values_.swap(other.values_);
        }

        /*!
         * @brief 迁移 CSR 的三个缓冲区并统一提交。
         *
         * @details 类型相同直接返回。类型不同时先深复制矩阵，在临时副本中逐个迁移行偏移、
         * 列索引和系数，全部成功后交换。任一中间分配或复制失败时，原矩阵和旧地址仍可用。
         * 调用方应在成功后更新依赖旧地址的稀疏描述符或借用视图。
         *
         * @param[in] strategy 三组缓冲区共同采用的目标策略。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         * @throws std::runtime_error 需要建立 Mapped 分配且目标设备不支持映射。
         */
        void changeMemoryType(MemoryStrategy strategy) {
            if (values_.memoryStrategy().index() == strategy.index()) {
                return;
            }
            CsrMatrix temporary(*this);
            temporary.rowOffsets_.changeMemoryType(strategy);
            temporary.columnIndices_.changeMemoryType(strategy);
            temporary.values_.changeMemoryType(strategy);
            swap(temporary);
        }

        /*!
         * @brief 按现有 CSR 条目顺序更新全部系数。
         *
         * @details 复制沿用已有数值地址及行列结构。存在重复列或显式零时仍按实际存储条目提供系数。
         *
         * @param[in] values 长度等于 nonZeroCount() 的主机数值范围。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 长度不匹配，或非空范围的主机地址为空。
         * @throws std::length_error 主机范围换算为字节时溢出。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyValuesFromHost(std::span<const T> values) { values_.copyFromHost(values); }

        /*!
         * @brief 查询矩阵行数。
         * @return 逻辑行数。
         */
        [[nodiscard]] std::size_t rowCount() const noexcept { return rowCount_; }

        /*!
         * @brief 查询矩阵列数。
         * @return 逻辑列数。
         */
        [[nodiscard]] std::size_t columnCount() const noexcept { return columnCount_; }

        /*!
         * @brief 查询存储条目数。
         * @return 数值缓冲区长度，每个重复或显式零条目各计一次。
         */
        [[nodiscard]] std::size_t nonZeroCount() const noexcept { return values_.size(); }

        /*!
         * @brief 查询分配策略的类别。
         * @return 当前 MemoryType，空存储也保留类别。
         */
        [[nodiscard]] MemoryType memoryType() const noexcept { return values_.memoryType(); }

        /*!
         * @brief 借用行偏移存储。
         * @return 行起点与末端偏移的缓冲区常量引用。
         */
        [[nodiscard]] const CudaBuffer<Index>& rowOffsets() const noexcept { return rowOffsets_; }

        /*!
         * @brief 借用列索引存储。
         * @return 按存储条目排列的零基列索引缓冲区常量引用。
         */
        [[nodiscard]] const CudaBuffer<Index>& columnIndices() const noexcept { return columnIndices_; }

        /*!
         * @brief 借用系数存储。
         * @return 按存储条目排列的系数缓冲区常量引用。
         */
        [[nodiscard]] const CudaBuffer<T>& values() const noexcept { return values_; }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 可写设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] T* deviceValues() { return values_.deviceData(); }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 只读设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] const T* deviceValues() const { return values_.deviceData(); }

    private:
        /*!
         * @brief 在分配前验证主机 CSR 的尺寸和索引。
         *
         * @details 依次检查索引类型的表示范围、数组长度与首尾偏移，再扫描所有行偏移与列索引。
         * 相邻偏移可相等，偏移须单调且不超过条目数。检查耗时随行数和存储条目数线性增长。
         *
         * @param[in] rows 矩阵行数。
         * @param[in] columns 矩阵列数。
         * @param[in] offsets 行偏移数组。
         * @param[in] indices 列索引数组。
         * @param[in] count 系数条目数。
         * @throws std::length_error 维度、条目数或行偏移长度无法表示。
         * @throws std::invalid_argument 数组长度、偏移或列索引无效。
         */
        static void validate(std::size_t rows, std::size_t columns, std::span<const Index> offsets,
                             std::span<const Index> indices, std::size_t count) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::CsrMatrix::validate", emberfield::NvtxColor::SkyBlue);
            if (!std::in_range<Index>(rows) || !std::in_range<Index>(columns) || !std::in_range<Index>(count) ||
                rows == std::numeric_limits<std::size_t>::max()) {
                throw std::length_error("CSR dimensions exceed the index range");
            }
            if (offsets.size() != rows + 1 || indices.size() != count || offsets.front() != 0 ||
                offsets.back() != static_cast<Index>(count)) {
                throw std::invalid_argument("Invalid CSR array sizes or endpoints");
            }
            Index previous{};
            for (const auto offset : offsets) {
                if (offset < previous || offset > static_cast<Index>(count)) {
                    throw std::invalid_argument("CSR row offsets must be nondecreasing and bounded");
                }
                previous = offset;
            }
            for (const auto column : indices) {
                if (column < 0 || static_cast<std::size_t>(column) >= columns) {
                    throw std::invalid_argument("CSR column index is out of range");
                }
            }
        }

        std::size_t rowCount_{}; //!< 矩阵行数。
        std::size_t columnCount_{}; //!< 矩阵列数。
        CudaBuffer<Index> rowOffsets_; //!< 每行起点及最后一行终点。
        CudaBuffer<Index> columnIndices_; //!< 每个非零元素的列索引。
        CudaBuffer<T> values_; //!< 与列索引逐项对应的非零元素值。
    };
} // namespace emberfield
