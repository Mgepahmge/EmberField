/**
 * @file include/Core/DataStructure/Storage/Vector.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义拥有连续元素存储的一维向量。
 *
 * @details Vector 通过 CudaBuffer 统一管理分配及传输，为线性代数算法提供长度、设备归属和借用地址。
 */
#pragma once

#include <Core/DataStructure/Storage/CudaBuffer.cuh>

namespace emberfield {
    /**
     * @class emberfield::Vector
     * @brief 拥有线性代数向量或工作向量所使用的连续一维存储。
     *
     * @details 长度由底层缓冲区决定。指定长度构造预留未初始化元素，从主机范围构造则同时准备初值。
     * 向量元素按零基下标连续存放。向量间的计算由借用设备地址的算子执行，调用方遵守算子对尺寸和设备的要求。
     * values() 借出只读缓冲区对象，读取数据时仍应根据策略选择适用的访问或传输接口。
     *
     * @par 工作区复用
     * 复制构造和赋值获得独立分配，适合需要保留副本的场景。长度固定时，可反复调用 copyDataFrom()
     * 覆盖现有工作区。策略迁移会替换底层分配，应在迁移成功后重新获取指针。外部异步操作应在读取、
     * 覆盖或释放它使用的地址之前完成。
     *
     * @tparam T 满足 BufferElement 的元素类型。具体算子可以进一步约束其接受的类型。
     *
     * @par 使用示例
     * 在同一设备上预建工作向量，复制一组主机初值后，将工作向量导回主机。
     * @code{.cpp}
     * #include <Core/DataStructure/Storage/Vector.cuh>
     * #include <array>
     *
     * std::array<double, 3> copyIntoWorkspace() {
     *     const std::array input{2.0, 4.0, 8.0};
     *     const emberfield::Vector<double> rhs(input);
     *     emberfield::Vector<double> workspace(rhs.size());
     *     workspace.copyDataFrom(rhs);
     *
     *     std::array<double, 3> output{};
     *     workspace.copyToHost(output);
     *     return output;
     * }
     * @endcode
     */
    template <BufferElement T>
    class Vector {
    public:
        using ValueType = T; //!< 向量元素类型。

        /*!
         * @brief 创建空向量。
         * @param[in] strategy 空向量记录的内存策略，默认 Global。
         */
        explicit Vector(MemoryStrategy strategy = GlobalMemory{}) noexcept : values_(strategy) {}

        /*!
         * @brief 为指定长度分配未初始化向量。
         *
         * @details 非空向量在当前设备分配。首次读取前，应由主机复制或设备算子写入需要使用的元素。
         *
         * @param[in] count 向量元素数。
         * @param[in] strategy 分配策略，默认 Global。
         * @throws std::length_error 所需元素数或总字节数超出 std::size_t 范围。
         * @throws CudaError 设备查询、分配或复制失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        explicit Vector(std::size_t count, MemoryStrategy strategy = GlobalMemory{}) : values_(count, strategy) {}

        /*!
         * @brief 复制主机范围并创建拥有初值的向量。
         *
         * @details 按输入长度分配并复制全部元素。完成后输入范围和向量各自独立，
         * 构造失败时清理本次的所有分配。
         *
         * @param[in] values 用于初始化的主机元素范围。
         * @param[in] strategy 分配策略，默认 Global。
         * @throws std::length_error 所需元素数或总字节数超出 std::size_t 范围。
         * @throws CudaError 设备查询、分配或复制失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        explicit Vector(std::span<const T> values, MemoryStrategy strategy = GlobalMemory{}) :
            values_(values, strategy) {}

        /*!
         * @brief 在来源设备上深复制存储与策略。
         * @param[in] other 来源对象。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换、分配或复制失败。
         * @throws std::runtime_error 复制 Mapped 分配时所属设备不支持映射。
         */
        Vector(const Vector& other) = default;
        /*!
         * @brief 接管来源存储的所有权。
         * @param[in,out] other 来源对象，转移后为空并保留其内存策略。
         */
        Vector(Vector&& other) noexcept = default;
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
        Vector& operator=(const Vector& other) = default;
        /*!
         * @brief 接管来源并释放当前存储。
         * @param[in,out] other 所有权来源，自移动时保留当前内容。
         * @return 当前对象。
         * @pre 释放目标旧存储前，其外部异步访问已结束。
         */
        Vector& operator=(Vector&& other) noexcept = default;
        /*!
         * @brief 释放向量的元素分配。
         * @pre 使用向量地址的外部异步操作已结束。
         */
        ~Vector() = default;

        /*!
         * @brief 将来源向量完整复制到现有工作区。
         *
         * @details 复用当前分配用于同长度向量的反复更新，返回后原目标地址仍可使用。
         *
         * @param[in] other 待复制的向量。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 元素数不同，或非空向量分属不同设备。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyDataFrom(const Vector& other) { values_.copyDataFrom(other.values_); }

        /*!
         * @brief 将类型化缓冲区完整复制到当前向量。
         *
         * @details 按连续元素顺序复制，沿用目标向量的长度、地址和策略。
         *
         * @param[in] other 提供全部元素的缓冲区。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 元素数不同，或非空存储分属不同设备。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyDataFrom(const CudaBuffer<T>& other) { values_.copyDataFrom(other); }

        /*!
         * @brief 迁移向量至指定内存策略。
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
         * @brief 导入向量的全部元素。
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
         * @brief 导出向量的全部元素。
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
         * @brief 交换完整存储状态和所有权。
         * @param[in,out] other 参与交换的对象。
         * @note 已借出的地址随原分配转移到另一个所有者。
         */
        void swap(Vector& other) noexcept { values_.swap(other.values_); }

        /*!
         * @brief 查询逻辑元素数。
         * @return 当前元素数，单位为个。
         */
        [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

        /*!
         * @brief 判断是否没有元素。
         * @return 元素数为零时返回 true。
         */
        [[nodiscard]] bool empty() const noexcept { return values_.empty(); }

        /*!
         * @brief 查询元素存储的字节数。
         * @return 当前载荷大小，单位为字节。
         */
        [[nodiscard]] std::size_t sizeBytes() const noexcept { return values_.sizeBytes(); }

        /*!
         * @brief 查询分配所属的 CUDA 设备。
         * @return CUDA 设备编号，空存储为 -1。
         */
        [[nodiscard]] int deviceId() const noexcept { return values_.deviceId(); }

        /*!
         * @brief 查询分配策略的类别。
         * @return 当前 MemoryType，空存储也保留类别。
         */
        [[nodiscard]] MemoryType memoryType() const noexcept { return values_.memoryType(); }

        /*!
         * @brief 借用当前内存策略。
         * @return 对象内部的策略常量引用。
         */
        [[nodiscard]] const MemoryStrategy& memoryStrategy() const noexcept { return values_.memoryStrategy(); }

        /*!
         * @brief 借用向量的存储接口。
         * @return 内部缓冲区的常量引用。
         */
        [[nodiscard]] const CudaBuffer<T>& values() const noexcept { return values_; }

        /*!
         * @brief 借用分配返回的原始地址。
         * @return 可写原始地址，空存储返回 nullptr。按当前策略解释地址。
         */
        [[nodiscard]] T* data() noexcept { return values_.data(); }

        /*!
         * @brief 借用分配返回的原始地址。
         * @return 只读原始地址，空存储返回 nullptr。按当前策略解释地址。
         */
        [[nodiscard]] const T* data() const noexcept { return values_.data(); }

        /*!
         * @brief 借用主机可访问的地址。
         * @return 可写主机地址，空存储返回 nullptr。
         * @pre 主机解引用前须完成外部异步访问。
         * @throws std::logic_error 非空 Global 存储。
         */
        [[nodiscard]] T* hostData() { return values_.hostData(); }

        /*!
         * @brief 借用主机可访问的地址。
         * @return 只读主机地址，空存储返回 nullptr。
         * @pre 主机解引用前须完成外部异步访问。
         * @throws std::logic_error 非空 Global 存储。
         */
        [[nodiscard]] const T* hostData() const { return values_.hostData(); }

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

    private:
        CudaBuffer<T> values_; //!< 独占向量的连续元素存储，不与其他向量共享所有权。
    };
} // namespace emberfield
