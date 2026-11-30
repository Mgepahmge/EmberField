/**
 * @file include/Core/DataStructure/Storage/CudaBuffer.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理设备相关存储的专有所有权及复制。
 *
 * @details 缓冲区按策略分配全局、统一或页锁定内存，记录设备和大小。转移接口区分深复制、移动及设备或主机访问限制。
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
     * @brief 管理连续 CUDA 存储，深拷贝和移动均采用来源内存策略。
     * @tparam T 满足 BufferElement 的元素类型，元素初值未定义。
     * @details 同步复制接口要求调用方先完成外部异步读写。数据指针遵循当前内存类型的
     * 可访问性，传入内核时使用 deviceData()；类型转换会使已有指针失效。
     *
     * @par 策略选择
     * 设备全局存储供 GPU 原语使用。Pinned 适合主机暂存，Mapped 同时有主机和设备访问地址，Managed 由 CUDA
     * 管理其驻留。使用地址时应选取与内存策略相符的访问入口。
     *
     * @par 所有权和外部操作
     * 拷贝重新分配并复制数据，移动转移底层存储。切换内存策略成功后，旧的指针和视图失效。若外部 stream
     * 正在使用该缓冲区，调用方须在复制、转换或释放前完成同步。
     *
     * @par 使用示例
     * @code
     * emberfield::CudaBuffer<double> values(3, emberfield::PinnedMemory{});
     * values.hostData()[0] = 1.0;
     * values.changeMemoryType(emberfield::GlobalMemory{});
     * @endcode
     */
    template <BufferElement T>
    class CudaBuffer {
    public:
        /*!
         * @brief 创建空缓冲区。
         * @param[in] strategy 内存策略。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code
         * emberfield::CudaBuffer<double> buffer;
         * @endcode
         */
        explicit CudaBuffer(MemoryStrategy strategy = GlobalMemory{}) noexcept : storage_(strategy) {}
        /*!
         * @brief 分配指定数量的未初始化元素。
         *
         * @details 把元素数转换为字节数后由底层所有者按策略分配。非空缓冲区记录当前 CUDA 设备；零元素时只保留策略信息。
         *
         * 缓冲区适用于平凡元素，分配后由调用方初始化。根据策略选择主机地址、设备地址或复制接口。
         *
         * @throws std::length_error 元素总字节数超出可表示范围。
         * @throws CudaError 设备查询或分配失败。
         *
         * @param[in] count 元素数。
         * @param[in] strategy 内存策略。
         * @pre 字节数不溢出，非零分配需要 CUDA。
         * @note 无返回值。
         * @code
         * emberfield::CudaBuffer<double> buffer(10);
         * @endcode
         */
        explicit CudaBuffer(std::size_t count, MemoryStrategy strategy = GlobalMemory{}) :
            storage_(detail::checkedProduct(count, sizeof(T)), strategy) {}
        /*!
         * @brief 从主机数组构造缓冲区。
         *
         * @details
         * 按主机数组的元素数和指定策略创建独立存储，再将所有元素复制进去。构造结束后缓冲区与原主机数组可分别持有。
         *
         * 分配新存储或复制失败时会清理已获取的内存。调用者仅需保持输入主机范围在本次构造期间有效。
         *
         * @throws CudaError 设备查询、分配或复制失败。
         *
         * @param[in] values 主机元素。
         * @param[in] strategy 内存策略。
         * @pre values 有效，非零分配需要 CUDA。
         * @note 无返回值。
         * @code
         * emberfield::CudaBuffer<double> buffer(std::span<const double>(values));
         * @endcode
         */
        explicit CudaBuffer(std::span<const T> values, MemoryStrategy strategy = GlobalMemory{}) :
            CudaBuffer(values.size(), strategy) {
            copyFromHost(values);
        }
        /*!
         * @brief 深拷贝数据及策略。
         * @param[in] other 来源。
         * @pre 异步访问已结束。
         * @note 无返回值。
         * @code
         * auto copy = buffer;
         * @endcode
         */
        CudaBuffer(const CudaBuffer& other) = default;
        /*!
         * @brief 接管数据及策略。
         * @param[in] other 来源，随后为空。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code
         * auto moved = std::move(buffer);
         * @endcode
         */
        CudaBuffer(CudaBuffer&& other) noexcept = default;
        /*!
         * @brief 深拷贝并覆盖原内存类型。
         * @param[in] other 来源。
         * @pre 异步访问已结束。
         * @return 当前对象。
         * @code
         * target = source;
         * @endcode
         */
        CudaBuffer& operator=(const CudaBuffer& other) = default;
        /*!
         * @brief 移动并覆盖原内存类型。
         * @param[in] other 来源，随后为空。
         * @pre 异步访问已结束。
         * @return 当前对象。
         * @code
         * target = std::move(source);
         * @endcode
         */
        CudaBuffer& operator=(CudaBuffer&& other) noexcept = default;
        /*!
         * @brief 自动释放资源，无参数。
         * @pre 外部异步访问已结束。
         * @note 无返回值。
         * @code
         * { emberfield::CudaBuffer<double> buffer; }
         * @endcode
         */
        ~CudaBuffer() = default;
        /*!
         * @brief 同步复制全部数据而保留目标类型及地址。
         *
         * @details 同步覆盖已分配的整个目标缓冲区。底层根据两个内存策略选择主机复制或 CUDA
         * 复制，目标的设备、地址和策略保持原样。
         *
         * 源与目标均为非空时须在同一设备。调用者完成异步访问后可通过该入口反复更新同一块已分配空间。
         *
         * @throws std::invalid_argument 元素数量或非空缓冲区的设备不相容。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         *
         * @param[in] other 来源。
         * @pre 元素数相同且非空存储属于同一设备，异步访问已结束。
         * @note 无返回值。
         * @code
         * target.copyDataFrom(source);
         * @endcode
         */
        void copyDataFrom(const CudaBuffer& other) { storage_.copyDataFrom(other.storage_); }
        /*!
         * @brief 保留数据并转换内存类型，失败不改变对象。
         *
         * @details
         * 新策略与当前属于不同类别时，空缓冲区只记住策略，非空缓冲区在原设备分配新存储并同步复制。成功后新策略和地址一起生效。
         *
         * 成功切换后用新的访问入口重新获取指针。分配或复制失败时原内容和地址保持有效。
         *
         * @throws CudaError 设备切换、分配或 CUDA 复制失败。
         *
         * @param[in] strategy 新策略。
         * @pre 异步访问已结束。
         * @note 无返回值。
         * @code
         * buffer.changeMemoryType(emberfield::MappedMemory{});
         * @endcode
         */
        void changeMemoryType(MemoryStrategy strategy) { storage_.changeMemoryType(strategy); }
        /*!
         * @brief 从主机同步导入全部元素。
         * @param[in] values 主机数组。
         * @pre 元素数相同，异步访问已结束。
         * @note 无返回值。
         * @code
         * buffer.copyFromHost(values);
         * @endcode
         */
        void copyFromHost(std::span<const T> values) {
            storage_.copyFromHost(values.data(), detail::checkedProduct(values.size(), sizeof(T)));
        }
        /*!
         * @brief 同步导出全部元素至主机。
         *
         * @details
         * 把全部元素复制到调用方提供的主机范围，要求其长度与缓冲区相同。成功返回时主机范围可用于结果读取或数值检查。
         *
         * 设备全局存储使用同步的设备到主机复制。其他策略可从对应主机地址复制。调用者先同步仍在更新该缓冲区的外部流。
         *
         * @param[out] values 用于接收全部元素的主机数组。
         * @throws std::invalid_argument 输出容量不匹配。
         * @throws CudaError 设备切换或 CUDA 复制失败。
         *
         * @pre 元素数相同，异步访问已结束。
         * @note 无返回值。
         * @code
         * buffer.copyToHost(values);
         * @endcode
         */
        void copyToHost(std::span<T> values) const {
            storage_.copyToHost(values.data(), detail::checkedProduct(values.size(), sizeof(T)));
        }
        /*!
         * @brief 交换所有权及策略。
         * @param[in] other 交换对象。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code
         * target.swap(source);
         * @endcode
         */
        void swap(CudaBuffer& other) noexcept { storage_.swap(other.storage_); }
        /*!
         * @brief 查询元素数，无参数、无额外约束。
         * @return 元素数。
         * @code
         * const auto count = buffer.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return storage_.sizeBytes() / sizeof(T); }
        /*!
         * @brief 查询是否为空，无参数、无额外约束。
         * @return 空时为真。
         * @code
         * const bool isEmpty = buffer.empty();
         * @endcode
         */
        [[nodiscard]] bool empty() const noexcept { return size() == 0; }
        /*!
         * @brief 查询字节数，无参数、无额外约束。
         * @return 字节数。
         * @code
         * const auto bytes = buffer.sizeBytes();
         * @endcode
         */
        [[nodiscard]] std::size_t sizeBytes() const noexcept { return storage_.sizeBytes(); }
        /*!
         * @brief 查询分配所属设备，无参数、无额外约束。
         * @return 设备编号，空缓冲区为 -1。
         * @code
         * const int device = buffer.deviceId();
         * @endcode
         */
        [[nodiscard]] int deviceId() const noexcept { return storage_.deviceId(); }
        /*!
         * @brief 查询类型，无参数、无额外约束。
         * @return 内存类别。
         * @code
         * const auto type = buffer.memoryType();
         * @endcode
         */
        [[nodiscard]] MemoryType memoryType() const noexcept { return storage_.memoryType(); }
        /*!
         * @brief 查询策略，无参数、无额外约束。
         * @return 策略常量引用。
         * @code
         * const auto& strategy = buffer.memoryStrategy();
         * @endcode
         */
        [[nodiscard]] const MemoryStrategy& memoryStrategy() const noexcept { return storage_.memoryStrategy(); }
        /*!
         * @brief 获取原始指针，无参数。
         * @pre 按内存类型在合适一端使用。
         * @return 原始地址。
         * @code
         * auto* pointer = buffer.data();
         * @endcode
         */
        [[nodiscard]] T* data() noexcept { return static_cast<T*>(storage_.data()); }
        /*!
         * @brief 获取只读原始指针，无参数。
         * @pre 按类型使用。
         * @return 只读原始地址。
         * @code
         * const auto* pointer = std::as_const(buffer).data();
         * @endcode
         */
        [[nodiscard]] const T* data() const noexcept { return static_cast<const T*>(storage_.data()); }
        /*!
         * @brief 获取主机地址，无参数。
         * @pre 非空 global 不可调用，异步访问已结束。
         * @return 主机地址。
         * @code
         * auto* pointer = buffer.hostData();
         * @endcode
         */
        [[nodiscard]] T* hostData() { return static_cast<T*>(storage_.hostData()); }
        /*!
         * @brief 获取只读主机地址，无参数。
         * @pre 同 hostData()。
         * @return 只读主机地址。
         * @code
         * const auto* pointer = std::as_const(buffer).hostData();
         * @endcode
         */
        [[nodiscard]] const T* hostData() const { return static_cast<const T*>(storage_.hostData()); }
        /*!
         * @brief 获取设备地址，无参数。
         * @pre 非空 pinned 不可调用，内核使用分配所属设备。
         * @return 设备地址。
         * @code
         * auto* pointer = buffer.deviceData();
         * @endcode
         */
        [[nodiscard]] T* deviceData() { return static_cast<T*>(storage_.deviceData()); }
        /*!
         * @brief 获取只读设备地址，无参数。
         * @pre 同 deviceData()。
         * @return 只读设备地址。
         * @code
         * const auto* pointer = std::as_const(buffer).deviceData();
         * @endcode
         */
        [[nodiscard]] const T* deviceData() const { return static_cast<const T*>(storage_.deviceData()); }

    private:
        detail::MemoryStorage storage_; //!< 负责字节存储、设备归属和策略的 RAII 对象。
    };
} // namespace emberfield
