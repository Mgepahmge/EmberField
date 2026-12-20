/**
 * @file include/Core/DataStructure/Storage/Memory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 CUDA 分配策略、错误类型和字节存储所有者。
 *
 * @details 策略标签确定主机与设备地址的可用性，也决定分配和释放方式。内部 MemoryStorage
 * 集中管理设备关联与整块数据传输。
 */
#pragma once

#include <cuda_runtime_api.h>

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <variant>

namespace emberfield {

    /**
     * @enum MemoryType
     * @brief 标识分配策略对应的地址访问方式。
     *
     * @details Global 可取得设备地址，Pinned 可取得主机地址，Mapped 可分别取得两端地址，
     * Managed 的两端访问接口返回同一分配地址。调用方通过 MemoryStrategy 传入策略，通过 MemoryType 查询类别。
     */
    enum class MemoryType {
        Global, //!< CUDA 设备全局内存。
        Pinned, //!< 页锁定主机内存。
        Mapped, //!< 同时建立设备映射的页锁定主机内存。
        Managed //!< CUDA 统一管理内存。
    };

    /**
     * @struct emberfield::GlobalMemory
     * @brief 使用 cudaMalloc 分配设备全局存储。主机通过传输入口读写。
     */
    struct GlobalMemory {};

    /**
     * @struct emberfield::PinnedMemory
     * @brief 使用 cudaMallocHost 分配页锁定的主机暂存区。包装层仅提供主机访问。
     */
    struct PinnedMemory {};

    /**
     * @struct emberfield::MappedMemory
     * @brief 使用 cudaHostAlloc 建立可映射的页锁定主机存储，要求分配设备支持主机内存映射。
     */
    struct MappedMemory {};

    /**
     * @struct emberfield::ManagedMemory
     * @brief 使用 cudaMallocManaged 分配统一内存，两端共享地址。访问时遵循 CUDA 同步约束。
     */
    struct ManagedMemory {};

    /// 限定为项目支持的 CUDA 分配策略。
    template <class T>
    concept MemoryPolicy = std::same_as<T, GlobalMemory> || std::same_as<T, PinnedMemory> ||
        std::same_as<T, MappedMemory> || std::same_as<T, ManagedMemory>;

    /// 保存运行时可切换的内存策略，通过静态重载分派实际分配操作。
    using MemoryStrategy = std::variant<GlobalMemory, PinnedMemory, MappedMemory, ManagedMemory>;

    /**
     * @class emberfield::CudaError
     * @brief 保留一次 CUDA 运行时失败的错误码与操作上下文。
     *
     * @details code() 用于按错误码分支处理，what() 返回操作名称与 CUDA 提供的错误说明。
     * 该类型可通过 std::runtime_error 基类捕获。
     */
    class CudaError : public std::runtime_error {
    public:
        /*!
         * @brief 将错误码与操作名称组合成异常。
         * @param[in] code CUDA 运行时错误码。
         * @param[in] operation 构造期间有效的 NUL 结尾操作名称。
         * @throws std::bad_alloc 生成异常消息时分配失败。
         */
        CudaError(cudaError_t code, const char* operation);
        /*!
         * @brief 读取记录的 CUDA 状态。
         * @return 构造时提供的错误码。
         */
        [[nodiscard]] cudaError_t code() const noexcept;

    private:
        cudaError_t code_; //!< 触发异常的 CUDA 错误码。
    };

    /**
     * @brief 提供数据结构内部使用的存储与尺寸检查设施。
     */
    namespace detail {

        /*!
         * @brief 计算可由 std::size_t 表示的维度积或字节数。
         *
         * @details 根据右因子检查允许的最大左因子，再执行乘法。任一因子为零时返回零，
         * 可用于为零长度矩阵保留逻辑尺寸而跳过分配。
         *
         * @param[in] left 左因子。
         * @param[in] right 右因子。
         * @return 两个因子的乘积。
         * @throws std::length_error 乘积超过 std::size_t 上界。
         */
        [[nodiscard]] std::size_t checkedProduct(std::size_t left, std::size_t right);

        /**
         * @class emberfield::detail::MemoryStorage
         * @brief 独占一段按策略分配的字节存储，并维护其设备归属。
         *
         * @details 非空分配同时记录原始地址、长度、当前 CUDA 设备及释放时所需的策略。
         * 空实例以空地址、零字节及 -1 设备号表示，仍保存策略。Pinned 与 Mapped 使用
         * cudaFreeHost，Global 与 Managed 使用 cudaFree。释放时尝试切换到所属设备，随后尝试恢复调用方设备。
         *
         * @par 传输和迁移
         * 整块复制要求字节数相等，两份非空分配属于同一设备。复制入口在该设备上下文中
         * 按策略选用 CUDA 复制或主机内存复制。Mapped 的设备地址在借用时单独查询。
         * 访问接口借出的地址由调用方按分配策略解释，且调用方负责协调外部流上的读写。
         *
         * @par 资源状态与异常
         * 深复制和策略转换在来源设备上准备副本。成功后交换状态一次提交，
         * 中途失败时临时所有者释放新资源，原对象的分配和借用地址仍有效。
         * 移动转移分配与设备归属，来源恢复为空并保留原策略。
         *
         * @par 使用示例
         * 内部包装可导入一段主机字节，迁移分配后导出。当前线程已选定 CUDA 设备。
         * @code{.cpp}
         * #include <Core/DataStructure/Storage/Memory.cuh>
         * #include <array>
         *
         * std::array<unsigned char, 4> migrateBytes() {
         *     const std::array<unsigned char, 4> input{1, 2, 3, 4};
         *     emberfield::detail::MemoryStorage bytes(input.size(), emberfield::PinnedMemory{});
         *     bytes.copyFromHost(input.data(), input.size());
         *     bytes.changeMemoryType(emberfield::GlobalMemory{});
         *
         *     std::array<unsigned char, 4> output{};
         *     bytes.copyToHost(output.data(), output.size());
         *     return output;
         * }
         * @endcode
         */
        class MemoryStorage {
        public:
            /*!
             * @brief 创建仅携带策略的空存储。
             * @param[in] strategy 初始内存策略，默认 Global。
             */
            explicit MemoryStorage(MemoryStrategy strategy = GlobalMemory{}) noexcept;
            /*!
             * @brief 在当前 CUDA 设备上建立指定字节数的分配。
             *
             * @details 零字节只保留策略。非空时先取得当前设备编号，再由策略选择 CUDA 分配例程。
             * 获得地址后记录字节长度，内容由调用方初始化。
             *
             * @param[in] bytes 分配字节数。
             * @param[in] strategy 分配与释放规则。
             * @throws CudaError 设备查询、能力查询或 CUDA 分配失败。
             * @throws std::runtime_error 选择 Mapped 且当前设备不支持映射。
             */
            MemoryStorage(std::size_t bytes, MemoryStrategy strategy);
            /*!
             * @brief 在来源设备上深复制存储与策略。
             * @param[in] other 来源对象。
             * @pre 调用方已完成可能与本操作冲突的外部异步访问。
             * @throws CudaError 设备切换、分配或复制失败。
             * @throws std::runtime_error 复制 Mapped 分配时所属设备不支持映射。
             */
            MemoryStorage(const MemoryStorage& other);
            /*!
             * @brief 接管来源存储的所有权。
             * @param[in,out] other 来源对象，转移后为空并保留其内存策略。
             */
            MemoryStorage(MemoryStorage&& other) noexcept;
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
            MemoryStorage& operator=(const MemoryStorage& other);
            /*!
             * @brief 接管来源并释放当前存储。
             * @param[in,out] other 所有权来源，自移动时保留当前内容。
             * @return 当前对象。
             * @pre 释放目标旧存储前，其外部异步访问已结束。
             */
            MemoryStorage& operator=(MemoryStorage&& other) noexcept;
            /*!
             * @brief 按记录的策略释放分配并清理存储状态。
             * @pre 外部对当前存储的异步访问已结束。
             */
            ~MemoryStorage() noexcept;
            /*!
             * @brief 交换完整存储状态和所有权。
             * @param[in,out] other 参与交换的对象。
             * @note 已借出的地址随原分配转移到另一个所有者。
             */
            void swap(MemoryStorage& other) noexcept;
            /*!
             * @brief 复制等长存储的全部字节并复用目标地址。
             *
             * @details 自复制或零字节复制直接返回。对两个非空对象，检查设备归属相等并激活该设备。
             * 双方均可从主机访问时使用 memmove，任一方为 Global 时使用 cudaMemcpyDefault。
             * 已有地址及内存策略保留。
             *
             * @param[in] other 来源字节存储。
             * @pre 调用方已完成可能与本操作冲突的外部异步访问。
             * @throws std::invalid_argument 字节数不等，或非空分配分属不同设备。
             * @throws CudaError 设备切换或传输失败。
             */
            void copyDataFrom(const MemoryStorage& other);
            /*!
             * @brief 迁移字节存储至指定内存策略。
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
            void changeMemoryType(MemoryStrategy strategy);
            /*!
             * @brief 导入字节存储的全部字节。
             *
             * @details 全局内存使用主机到设备的 CUDA 复制。
             * 其余策略通过主机地址复制。传输要求输入长度与当前存储相等，零长度直接返回。
             *
             * @param[in] source 包含全部输入的主机地址。
             * @param[in] bytes 主机范围的字节数，须与当前存储相等。
             * @pre 调用方已完成可能与本操作冲突的外部异步访问。
             * @throws std::invalid_argument 主机范围长度不匹配，或非空范围的地址为空。
             * @throws CudaError 设备切换或 CUDA 复制失败。
             */
            void copyFromHost(const void* source, std::size_t bytes);
            /*!
             * @brief 导出字节存储的全部字节。
             *
             * @details 全局内存使用设备到主机的 CUDA 复制。
             * 其余策略通过主机地址复制。传输要求输出长度与当前存储相等，零长度直接返回。
             *
             * @param[out] target 用于接收全部输出的主机地址。
             * @param[in] bytes 主机范围的字节数，须与当前存储相等。
             * @pre 调用方已完成可能与本操作冲突的外部异步访问。
             * @throws std::invalid_argument 主机范围长度不匹配，或非空范围的地址为空。
             * @throws CudaError 设备切换或 CUDA 复制失败。
             */
            void copyToHost(void* target, std::size_t bytes) const;
            /*!
             * @brief 借用分配返回的地址。
             * @return 原始可写地址，空存储返回 nullptr。按当前策略解释地址。
             */
            [[nodiscard]] void* data() noexcept;
            /*!
             * @brief 借用分配返回的只读地址。
             * @return 原始只读地址，空存储返回 nullptr。按当前策略解释地址。
             */
            [[nodiscard]] const void* data() const noexcept;
            /*!
             * @brief 获取可交给分配所属设备的地址。
             *
             * @details Global 与 Managed 返回分配地址。Mapped 在所属设备上查询主机分配的设备映射。
             * 返回值借用当前分配，调用方在提交内核时应选择相应设备。
             *
             * @return 当前分配的设备地址，空存储返回 nullptr。
             * @throws std::logic_error 非空 Pinned 存储。
             * @throws CudaError Mapped 地址查询或设备切换失败。
             */
            [[nodiscard]] void* deviceData() const;
            /*!
             * @brief 获取可从主机解引用的地址。
             * @return 主机地址，空存储返回 nullptr。
             * @pre 读写地址前须完成冲突的外部异步操作。
             * @throws std::logic_error 非空 Global 存储。
             */
            [[nodiscard]] void* hostData() const;
            /*!
             * @brief 查询元素存储的字节数。
             * @return 当前载荷大小，单位为字节。
             */
            [[nodiscard]] std::size_t sizeBytes() const noexcept;
            /*!
             * @brief 查询分配所属的 CUDA 设备。
             * @return CUDA 设备编号，空存储为 -1。
             */
            [[nodiscard]] int deviceId() const noexcept;
            /*!
             * @brief 查询分配策略的类别。
             * @return 当前 MemoryType，空存储也保留类别。
             */
            [[nodiscard]] MemoryType memoryType() const noexcept;
            /*!
             * @brief 借用当前内存策略。
             * @return 对象内部的策略常量引用。
             */
            [[nodiscard]] const MemoryStrategy& memoryStrategy() const noexcept;

        private:
            void release() noexcept; //!< 在所属设备上释放资源，并清空存储状态。
            void* data_{}; //!< CUDA 分配返回的原始地址。
            std::size_t bytes_{}; //!< 当前分配的字节数。
            int device_{-1}; //!< 分配所属 CUDA 设备，空存储为 -1。
            MemoryStrategy strategy_; //!< 控制分配与释放方式的策略对象。
        };
    } // namespace detail
} // namespace emberfield
