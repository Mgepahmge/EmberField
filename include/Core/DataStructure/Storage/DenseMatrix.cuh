/**
 * @file include/Core/DataStructure/Storage/DenseMatrix.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义连续行主序的稠密矩阵存储。
 *
 * @details DenseMatrix 将行列尺寸与类型化缓冲区共同管理，提供整矩阵传输和按行列索引的主机访问。
 */
#pragma once

#include <Core/DataStructure/Storage/CudaBuffer.cuh>

namespace emberfield {
    /**
     * @class emberfield::DenseMatrix
     * @brief 拥有固定行列尺寸的行主序稠密矩阵。
     *
     * @details 元素 (row, column) 位于线性下标 row * columnCount() + column。各行紧密相邻，
     * 主机导入、导出和设备访问均使用这一排列。构造检查形状积和分配字节数。
     * 默认形状为 0 × 0，也可通过尺寸构造得到某一维为零的矩阵，此时逻辑形状仍保留。
     *
     * @par 读取与更新
     * 在主机可访问的非空矩阵上，at() 检查行列边界后返回元素引用。Global 矩阵可批量导入导出，
     * 也可将设备地址交给遵循行主序的计算接口。copyDataFrom() 要求形状逐维相同。
     * 从 CudaBuffer 复制时按现有形状解释缓冲区的连续元素。
     *
     * @par 所有权与借用
     * 深复制保留形状并获得独立分配。覆盖式复制复用当前地址，迁移策略成功会替换地址。
     * 调用方须在外部异步计算完成后读取、改写或释放其借用的存储。
     *
     * @tparam T 满足 BufferElement 的平凡元素类型。
     *
     * @par 使用示例
     * 主机按行填充一个 2 × 3 矩阵，修改第二行中间元素，再导回连续数组。
     * @code{.cpp}
     * #include <Core/DataStructure/Storage/DenseMatrix.cuh>
     * #include <array>
     *
     * std::array<double, 6> assembleDenseRows() {
     *     const std::array rows{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
     *     emberfield::DenseMatrix<double> matrix(2, 3, emberfield::PinnedMemory{});
     *     matrix.copyFromHost(rows);
     *     matrix.at(1, 1) = 9.0;
     *
     *     std::array<double, 6> output{};
     *     matrix.copyToHost(output);
     *     return output;
     * }
     * @endcode
     */
    template <BufferElement T>
    class DenseMatrix {
    public:
        using ValueType = T; //!< 矩阵元素类型。
        /*!
         * @brief 构造形状为 0 × 0 的空矩阵。
         */
        DenseMatrix() = default;

        /*!
         * @brief 按给定形状分配未初始化的行主序矩阵。
         *
         * @details 先检查行数与列数的乘积，再由 CudaBuffer 检查元素总字节数。
         * 任一维为零时保留行列值并得到空缓冲区。非空元素由调用方初始化。
         *
         * @param[in] rows 逻辑行数。
         * @param[in] columns 逻辑列数。
         * @param[in] strategy 分配策略，默认 Global。
         * @throws std::length_error 所需元素数或总字节数超出 std::size_t 范围。
         * @throws CudaError 设备查询、分配或复制失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        DenseMatrix(std::size_t rows, std::size_t columns, MemoryStrategy strategy = GlobalMemory{}) :
            rowCount_(rows), columnCount_(columns), values_(detail::checkedProduct(rows, columns), strategy) {}

        /*!
         * @brief 在来源设备上深复制存储与策略。
         * @param[in] other 来源对象。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换、分配或复制失败。
         * @throws std::runtime_error 复制 Mapped 分配时所属设备不支持映射。
         */
        DenseMatrix(const DenseMatrix& other) = default;

        /*!
         * @brief 接管来源存储的所有权。
         * @param[in,out] other 来源对象，转移后恢复为默认空矩阵。
         */
        DenseMatrix(DenseMatrix&& other) noexcept { swap(other); }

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
        DenseMatrix& operator=(const DenseMatrix& other) {
            if (this != &other) {
                DenseMatrix temporary(other);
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
        DenseMatrix& operator=(DenseMatrix&& other) noexcept {
            if (this != &other) {
                DenseMatrix temporary(std::move(other));
                swap(temporary);
            }
            return *this;
        }

        /*!
         * @brief 交换完整存储状态和所有权。
         * @param[in,out] other 参与交换的对象。
         * @note 已借出的地址随原分配转移到另一个所有者。
         */
        void swap(DenseMatrix& other) noexcept {
            std::swap(rowCount_, other.rowCount_);
            std::swap(columnCount_, other.columnCount_);
            values_.swap(other.values_);
        }

        /*!
         * @brief 将同形状矩阵复制到当前分配。
         *
         * @details 行数和列数分别检查，即使元素总数相同也须具有相同行列尺寸。
         * 检查通过后按行主序覆盖全部元素，同时复用目标分配。
         *
         * @param[in] other 待复制的矩阵。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 形状不同或非空矩阵分属不同设备。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyDataFrom(const DenseMatrix& other) {
            if (rowCount_ != other.rowCount_ || columnCount_ != other.columnCount_) {
                throw std::invalid_argument("Dense matrix shapes must match");
            }
            values_.copyDataFrom(other.values_);
        }

        /*!
         * @brief 迁移矩阵存储至指定内存策略。
         *
         * @details 同类别请求直接返回。非空时在原设备创建新存储并复制，完成后提交。
         * 出现分配或复制错误时原存储仍可用。成功迁移后应重新获取借用地址。
         * 空存储切换后仍为空。
         *
         * @param[in] strategy 目标内存策略。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         * @throws std::runtime_error 需要建立 Mapped 分配且目标设备不支持映射。
         */
        void changeMemoryType(MemoryStrategy strategy) { values_.changeMemoryType(strategy); }

        /*!
         * @brief 导入矩阵的全部行主序元素。
         *
         * @details 全局内存使用主机到设备的 CUDA 复制。
         * 其余策略通过主机地址复制。传输要求输入长度与当前存储相等，零长度直接返回。
         *
         * @param[in] values 包含全部输入的主机范围。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 主机范围长度不匹配，或非空范围的地址为空。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         * @throws std::length_error 主机范围换算为字节时溢出。
         */
        void copyFromHost(std::span<const T> values) { values_.copyFromHost(values); }

        /*!
         * @brief 用连续缓冲区覆盖矩阵元素。
         *
         * @details 要求元素数相同，按目标行主序解释来源数组。目标形状、地址和策略保留。
         *
         * @param[in] values 依行主序排列的全部元素。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 元素数不同，或非空存储分属不同设备。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyValuesFrom(const CudaBuffer<T>& values) { values_.copyDataFrom(values); }

        /*!
         * @brief 导出矩阵的全部行主序元素。
         *
         * @details 全局内存使用设备到主机的 CUDA 复制。
         * 其余策略通过主机地址复制。传输要求输出长度与当前存储相等，零长度直接返回。
         *
         * @param[out] values 用于接收全部输出的主机范围。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 主机范围长度不匹配，或非空范围的地址为空。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         * @throws std::length_error 主机范围换算为字节时溢出。
         */
        void copyToHost(std::span<T> values) const { values_.copyToHost(values); }

        /*!
         * @brief 查询矩阵行数。
         * @return 构造或赋值确定的逻辑行数。
         */
        [[nodiscard]] std::size_t rowCount() const noexcept { return rowCount_; }

        /*!
         * @brief 查询矩阵列数。
         * @return 构造或赋值确定的逻辑列数。
         */
        [[nodiscard]] std::size_t columnCount() const noexcept { return columnCount_; }

        /*!
         * @brief 借用底层元素缓冲区。
         * @return 行主序缓冲区的常量引用。
         */
        [[nodiscard]] const CudaBuffer<T>& values() const noexcept { return values_; }

        /*!
         * @brief 查询分配策略的类别。
         * @return 当前 MemoryType，空存储也保留类别。
         */
        [[nodiscard]] MemoryType memoryType() const noexcept { return values_.memoryType(); }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 可写设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] T* deviceData() { return values_.deviceData(); }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 只读设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] const T* deviceData() const { return values_.deviceData(); }

        /*!
         * @brief 取得指定位置的可写主机元素引用。
         *
         * @param[in] row 零基行索引。
         * @param[in] column 零基列索引。
         * @return 所选元素的可写引用，底层存储有效期间可用。
         * @pre 主机访问前须完成会与其冲突的外部异步操作。
         * @throws std::out_of_range 行或列索引越界。
         * @throws std::logic_error 索引有效但存储为 Global。
         */
        T& at(std::size_t row, std::size_t column) { return const_cast<T&>(std::as_const(*this).at(row, column)); }

        /*!
         * @brief 取得指定位置的只读主机元素引用。
         *
         * @param[in] row 零基行索引。
         * @param[in] column 零基列索引。
         * @return 所选元素的常量引用，底层存储有效期间可用。
         * @pre 主机访问前须完成会与其冲突的外部异步操作。
         * @throws std::out_of_range 行或列索引越界。
         * @throws std::logic_error 索引有效但存储为 Global。
         */
        const T& at(std::size_t row, std::size_t column) const {
            if (row >= rowCount_ || column >= columnCount_) {
                throw std::out_of_range("Dense matrix index is out of range");
            }
            return values_.hostData()[row * columnCount_ + column];
        }

    private:
        std::size_t rowCount_{}; //!< 矩阵行数。
        std::size_t columnCount_{}; //!< 矩阵列数。
        CudaBuffer<T> values_; //!< 行主序元素存储。
    };
} // namespace emberfield
