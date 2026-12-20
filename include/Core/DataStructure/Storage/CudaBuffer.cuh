/**
 * @file include/Core/DataStructure/Storage/CudaBuffer.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义拥有连续 CUDA 元素存储的类型化缓冲区。
 *
 * @details CudaBuffer 将元素规格换算为字节数，借助 MemoryStorage 管理设备关联、策略和数据传输。
 */
#pragma once

#include <Core/DataStructure/Storage/Memory.cuh>

#include <span>
#include <type_traits>
#include <utility>

namespace emberfield {
    /// 限定可按字节传输且不需要运行构造、析构函数的非 cv 元素。
    template <class T>
    concept BufferElement = std::is_trivially_copyable_v<T> && std::is_trivially_default_constructible_v<T> &&
        std::is_trivially_destructible_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T> && !std::is_pointer_v<T> &&
        (alignof(T) <= alignof(std::max_align_t));

    /**
     * @class emberfield::CudaBuffer
     * @brief 在一个 CUDA 设备上下文中管理连续平凡元素的独占存储。
     *
     * @details 缓冲区把元素数换算为字节数后分配，逻辑长度由底层分配的字节数推导。
     * 指定长度构造得到未初始化元素，从主机范围构造会填满全部元素。空缓冲区保留内存策略，
     * 设备编号为 -1，可用于延迟分配。非空缓冲区记录创建分配时当前设备，包括页锁定主机存储。
     *
     * @par 访问地址与同步
     * Global 通过设备地址供 CUDA 操作使用，主机通过复制接口访问。Pinned 提供页锁定的主机暂存。
     * Mapped 分别用 hostData() 和 deviceData() 获取主机地址和设备映射地址。
     * Managed 从两个接口返回同一统一内存地址。主机读写前，应完成与之冲突的 GPU 操作。
     * 这些地址借用当前分配，调用方负责让底层存储覆盖外部流的使用期。
     *
     * @par 复制、复用和迁移
     * 深复制继承来源的设备和分配策略。反复载入同尺寸数据可用 copyDataFrom() 或 copyFromHost()
     * 覆盖现有分配。换策略时在原设备准备新存储并复制后提交，成功后须重取借用地址。
     * 复制赋值与策略切换通过临时资源提交，分配或传输失败时保留原存储。
     *
     * @tparam T 满足 BufferElement 的元素类型，可按字节复制，分配时无需构造元素。
     *
     * @par 使用示例
     * 先在主机暂存区填充全部元素，再迁移至设备并读取结果。调用线程已选择目标 CUDA 设备。
     * @code{.cpp}
     * #include <Core/DataStructure/Storage/CudaBuffer.cuh>
     * #include <array>
     *
     * std::array<double, 3> transferThroughDevice() {
     *     emberfield::CudaBuffer<double> buffer(3, emberfield::PinnedMemory{});
     *     const std::array input{1.0, 2.0, 3.0};
     *     buffer.copyFromHost(input);
     *     buffer.changeMemoryType(emberfield::GlobalMemory{});
     *
     *     std::array<double, 3> output{};
     *     buffer.copyToHost(output);
     *     return output;
     * }
     * @endcode
     */
    template <BufferElement T>
    class CudaBuffer {
    public:
        /*!
         * @brief 创建只记录策略的空缓冲区。
         * @param[in] strategy 未来分配使用的内存策略，默认 Global。
         */
        explicit CudaBuffer(MemoryStrategy strategy = GlobalMemory{}) noexcept : storage_(strategy) {}

        /*!
         * @brief 分配指定数量的未初始化元素。
         *
         * @details 先检查 count * sizeof(T)，再交给字节存储所有者分配。
         * 零元素请求只记录策略。非空分配绑定调用时的当前 CUDA 设备。
         *
         * @param[in] count 元素数。
         * @param[in] strategy 内存策略，默认 Global。
         * @throws std::length_error 所需元素数或总字节数超出 std::size_t 范围。
         * @throws CudaError 设备查询、分配或复制失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        explicit CudaBuffer(std::size_t count, MemoryStrategy strategy = GlobalMemory{}) :
            storage_(detail::checkedProduct(count, sizeof(T)), strategy) {}

        /*!
         * @brief 用主机数据初始化独立的缓冲区。
         *
         * @details 按输入元素数分配后复制整个主机范围，成功后可释放输入。
         * 传输失败时由成员析构释放本次已获得的存储。
         *
         * @param[in] values 有效的主机元素范围。
         * @param[in] strategy 内存策略，默认 Global。
         * @throws std::length_error 所需元素数或总字节数超出 std::size_t 范围。
         * @throws CudaError 设备查询、分配或复制失败。
         * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
         */
        explicit CudaBuffer(std::span<const T> values, MemoryStrategy strategy = GlobalMemory{}) :
            CudaBuffer(values.size(), strategy) {
            copyFromHost(values);
        }

        /*!
         * @brief 在来源设备上深复制存储与策略。
         * @param[in] other 来源对象。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws CudaError 设备切换、分配或复制失败。
         * @throws std::runtime_error 复制 Mapped 分配时所属设备不支持映射。
         */
        CudaBuffer(const CudaBuffer& other) = default;
        /*!
         * @brief 接管来源存储的所有权。
         * @param[in,out] other 来源对象，转移后为空并保留其内存策略。
         */
        CudaBuffer(CudaBuffer&& other) noexcept = default;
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
        CudaBuffer& operator=(const CudaBuffer& other) = default;
        /*!
         * @brief 接管来源并释放当前存储。
         * @param[in,out] other 所有权来源，自移动时保留当前内容。
         * @return 当前对象。
         * @pre 释放目标旧存储前，其外部异步访问已结束。
         */
        CudaBuffer& operator=(CudaBuffer&& other) noexcept = default;
        /*!
         * @brief 析构时释放当前 CUDA 分配。
         * @pre 外部对该分配的异步使用已结束。
         */
        ~CudaBuffer() = default;

        /*!
         * @brief 覆盖当前缓冲区的全部元素。
         *
         * @details 目标沿用原有设备、策略及地址。两个地址均可主机访问时执行主机复制，
         * 任一端为 Global 时通过 CUDA 复制。空缓冲区及自复制直接返回。
         *
         * @param[in] other 持有待复制元素的缓冲区。
         * @pre 调用方已完成可能与本操作冲突的外部异步访问。
         * @throws std::invalid_argument 元素数不相同，或两个非空缓冲区分属不同设备。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         */
        void copyDataFrom(const CudaBuffer& other) { storage_.copyDataFrom(other.storage_); }

        /*!
         * @brief 迁移缓冲区至指定内存策略。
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
        void changeMemoryType(MemoryStrategy strategy) { storage_.changeMemoryType(strategy); }

        /*!
         * @brief 导入缓冲区的全部元素。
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
        void copyFromHost(std::span<const T> values) {
            storage_.copyFromHost(values.data(), detail::checkedProduct(values.size(), sizeof(T)));
        }

        /*!
         * @brief 导出缓冲区的全部元素。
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
        void copyToHost(std::span<T> values) const {
            storage_.copyToHost(values.data(), detail::checkedProduct(values.size(), sizeof(T)));
        }

        /*!
         * @brief 交换完整存储状态和所有权。
         * @param[in,out] other 参与交换的对象。
         * @note 已借出的地址随原分配转移到另一个所有者。
         */
        void swap(CudaBuffer& other) noexcept { storage_.swap(other.storage_); }

        /*!
         * @brief 查询逻辑元素数。
         * @return 当前元素数，单位为个。
         */
        [[nodiscard]] std::size_t size() const noexcept { return storage_.sizeBytes() / sizeof(T); }

        /*!
         * @brief 判断是否没有元素。
         * @return 元素数为零时返回 true。
         */
        [[nodiscard]] bool empty() const noexcept { return size() == 0; }

        /*!
         * @brief 查询元素存储的字节数。
         * @return 当前载荷大小，单位为字节。
         */
        [[nodiscard]] std::size_t sizeBytes() const noexcept { return storage_.sizeBytes(); }

        /*!
         * @brief 查询分配所属的 CUDA 设备。
         * @return CUDA 设备编号，空存储为 -1。
         */
        [[nodiscard]] int deviceId() const noexcept { return storage_.deviceId(); }

        /*!
         * @brief 查询分配策略的类别。
         * @return 当前 MemoryType，空存储也保留类别。
         */
        [[nodiscard]] MemoryType memoryType() const noexcept { return storage_.memoryType(); }

        /*!
         * @brief 借用当前内存策略。
         * @return 对象内部的策略常量引用。
         */
        [[nodiscard]] const MemoryStrategy& memoryStrategy() const noexcept { return storage_.memoryStrategy(); }

        /*!
         * @brief 借用分配返回的原始地址。
         * @return 可写原始地址，空存储返回 nullptr。按当前策略解释地址。
         */
        [[nodiscard]] T* data() noexcept { return static_cast<T*>(storage_.data()); }

        /*!
         * @brief 借用分配返回的原始地址。
         * @return 只读原始地址，空存储返回 nullptr。按当前策略解释地址。
         */
        [[nodiscard]] const T* data() const noexcept { return static_cast<const T*>(storage_.data()); }

        /*!
         * @brief 借用主机可访问的地址。
         * @return 可写主机地址，空存储返回 nullptr。
         * @pre 主机解引用前须完成外部异步访问。
         * @throws std::logic_error 非空 Global 存储。
         */
        [[nodiscard]] T* hostData() { return static_cast<T*>(storage_.hostData()); }

        /*!
         * @brief 借用主机可访问的地址。
         * @return 只读主机地址，空存储返回 nullptr。
         * @pre 主机解引用前须完成外部异步访问。
         * @throws std::logic_error 非空 Global 存储。
         */
        [[nodiscard]] const T* hostData() const { return static_cast<const T*>(storage_.hostData()); }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 可写设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] T* deviceData() { return static_cast<T*>(storage_.deviceData()); }

        /*!
         * @brief 借用分配所属设备可访问的地址。
         * @return 只读设备地址，空存储返回 nullptr。
         * @throws std::logic_error 非空 Pinned 存储。
         * @throws CudaError Mapped 地址查询或设备切换失败。
         */
        [[nodiscard]] const T* deviceData() const { return static_cast<const T*>(storage_.deviceData()); }

    private:
        detail::MemoryStorage storage_; //!< 负责字节存储、设备归属和策略的 RAII 对象。
    };
} // namespace emberfield
