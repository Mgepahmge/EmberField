/**
 * @file include/Backend/FEM/Assembly/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组装局部矩阵、局部载荷和流式设备切片。
 *
 * @details 入口根据符号计划把按模板排列的局部条目累加到规范 CSR
 * 和全局向量中。设备累加器负责映射缓存、工作区和候选数值存储，由 Core 执行分组归约和提交。
 *
 * 调用方选择整批组装或顺序提交切片。切片失败时检查结果或异常，只有完成的矩阵和载荷能通过释放接口交给上层。
 */
/**
 * @namespace emberfield::assembly::detail
 * @brief 保存装配计划的内部实现和只读访问辅助接口。
 */

#pragma once
#include <Backend/FEM/Assembly/Plan.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
namespace emberfield::assembly {
    using Matrix = CsrMatrix<double, Index>; //!< 规范全局双精度64位CSR。
    /**
     * @struct emberfield::assembly::AssemblyValues
     * @brief 接管完整组装结果的组合值。
     * @code{.cpp}
     * auto values = std::move(accumulator).release();
     * @endcode
     */
    struct AssemblyValues {
        Matrix matrix_; //!< 全局矩阵所有权。
        Vector<double> load_; //!< 全局载荷所有权。
    };

    class AssemblyAccumulator;
    namespace detail {
        /**
         * @class emberfield::assembly::detail::DeviceAssemblyPlan
         * @brief 有界稳定分段映射缓存，同计划多个累加器可串行共享；不含目标数值。
         * @code{.cpp}
         * auto cache = std::make_shared<DeviceAssemblyPlan>(plan);
         * @endcode
         */
        class DeviceAssemblyPlan {
        public:
            /*!
             * @brief 绑定来源及设备。
             *
             * @details
             * 保留符号组装计划并记录当前设备。切片的局部到全局映射在首次使用时构造，按切片起点、长度和矩阵或向量类别查找。
             *
             * cacheBytes
             * 限制可跨调用保留的设备映射。超出预算的切片可使用本次调用的临时映射。多个累加器共享执行计划时须串行调用，设备映射和候选空间均为可变状态。
             *
             * @throws std::invalid_argument 符号组装计划为空。
             *
             * @param[in] plan 固定计划。
             * @param[in] cacheBytes 设备映射驻留上限（主机仅构建临时）。
             * @pre 非空来源，当前设备可用；0禁用驻留。
             * @note 无。
             * @code{.cpp}
             * DeviceAssemblyPlan cache(plan, 64 * 1024 * 1024);
             * @endcode
             */
            explicit DeviceAssemblyPlan(std::shared_ptr<const AssemblyPlan> plan,
                                        std::size_t cacheBytes = 64ULL * 1024 * 1024);
            /*!
             * @brief 释放资源，无参数无额外前提。
             * @note 无。
             * @code{.cpp}
             * {
             *     DeviceAssemblyPlan c(plan);
             * }
             * @endcode
             */
            ~DeviceAssemblyPlan() noexcept;
            DeviceAssemblyPlan(const DeviceAssemblyPlan&) = delete; //!< 独占可变LRU与scratch。
            DeviceAssemblyPlan& operator=(const DeviceAssemblyPlan&) = delete; //!< 不复制。
            /*!
             * @brief 获取来源，无参数无前提。
             * @return 共享来源只读引用。
             * @code{.cpp}
             * auto p = cache.source();
             * @endcode
             */
            const std::shared_ptr<const AssemblyPlan>& source() const noexcept;
            /*!
             * @brief 获取映射构建次数，无参数无前提。
             * @return 累计次数。
             * @code{.cpp}
             * auto n = cache.mappingBuilds();
             * @endcode
             */
            std::size_t mappingBuilds() const noexcept;
            /*!
             * @brief 获取命中次数，无参数无前提。
             * @return 累计次数。
             * @code{.cpp}
             * auto n = cache.cacheHits();
             * @endcode
             */
            std::size_t cacheHits() const noexcept;

        private:
            friend class ::emberfield::assembly::AssemblyAccumulator;
            /*!
             * @brief 用固定映射稳定累加。
             * @param[in] first 起点。
             * @param[in] count 数量。
             * @param[in] entries 局部值。
             * @param[in] matrix 目标类别。
             * @param[out] output 目标数组。
             * @pre 参数已由累加器验证。
             * @return 无；检查全部成功才提交。
             * @code{.cpp}
             * accumulate(first, count, entries, true, out);
             * @endcode
             */
            void accumulate(std::size_t first, std::size_t count, const CudaBuffer<double>& entries, bool matrix,
                            double* output);
            struct Impl; //!< 不可变映射LRU与独占next/status。
            std::unique_ptr<Impl> impl_; //!< 设备执行资源。
        };
    } // namespace detail
    /**
     * @class emberfield::assembly::AssemblyAccumulator
     * @brief 基于共享符号计划持有可复用设备累加状态。
     * @details 每次add先在候选中归约并检查，再统一提交；参数或数值校验失败保留旧状态。
     * CUDA执行故障后应丢弃累加器，不能依赖故障提交的完整性。
     * 不可并发修改同一实例；输入条目必须严格按指定模板切片平铺。
     * @par 使用示例
     * @code{.cpp}
     * // plan 由所有单元的局部自由度模板构建。两个设备数组覆盖相同模板区间。
     * AssemblyAccumulator accumulator(plan);
     * const auto count = plan->stencils().size();
     * if (count != 0) {
     *     accumulator.addMatrix(0, count, matrixEntries);
     *     accumulator.addVector(0, count, vectorEntries);
     * }
     *
     * // 保持设备数组和计划同源，成功累加后移交全局数值。
     * auto assembled = std::move(accumulator).release();
     * const auto dofCount = assembled.matrix_.rowCount();
     * @endcode
     */
    class AssemblyAccumulator {
    public:
        /*!
         * @brief 分配零矩阵载荷。
         *
         * @details 为符号计划创建新的设备执行状态，再用计划中的行偏移与列号建立全局
         * CSR。设备上的矩阵数值和载荷均初始化为零。
         *
         * 累加器独立拥有结果和初始执行缓存，可以按连续模板切片追加矩阵或载荷，最后用 release
         * 移出结果。尚未收到局部贡献的槽位保持零。
         *
         * @throws std::invalid_argument 符号组装计划为空。
         *
         * @param[in] plan 共享符号计划。
         * @pre 非空，当前CUDA设备可用。
         * @note 无返回；参数/资源错误传播。
         * @code{.cpp}
         * AssemblyAccumulator a(plan);
         * @endcode
         */
        explicit AssemblyAccumulator(std::shared_ptr<const AssemblyPlan> plan);
        /*!
         * @brief 串行共享映射与scratch，矩阵/载荷仍独立拥有。
         *
         * @details
         * 用符号计划提供稀疏结构，为本累加器独立分配和清零矩阵数值、索引及载荷。已有执行状态必须持有完全相同的符号计划。
         *
         * 共享的是切片到全局槽位的映射缓存和归约工作区。各累加器可在同一设备依次使用缓存，最终分别移出自己的数值结果。
         *
         * @throws std::invalid_argument 计划或执行状态为空，或二者来源不一致。
         *
         * @param[in] plan 固定计划。
         * @param[in] execution 同源设备缓存。
         * @pre 同源、同设备且不并发。
         * @note 无。
         * @code{.cpp}
         * AssemblyAccumulator a(plan, cache);
         * @endcode
         */
        AssemblyAccumulator(std::shared_ptr<const AssemblyPlan> plan,
                            std::shared_ptr<detail::DeviceAssemblyPlan> execution);
        /*!
         * @brief 稳定散加局部方阵。
         *
         * @details 按符号计划的矩阵偏移解释连续设备缓冲区。每个模板依照局部行主序提供方阵条目，执行计划定位对应的 CSR
         * 数值槽，对落到同一槽的贡献按稳定顺序归并。
         *
         * 输入范围和条目数量须与模板切片完全一致。设备归约先生成候选数值，通过有限值校验后再累加到此累加器的结果。
         *
         * @throws std::out_of_range 切片为空或越界。
         * @throws std::invalid_argument 条目数或设备与累加器不相容。
         *
         * @param[in] firstStencil 首模板。
         * @param[in] count 模板数。
         * @param[in] entries 设备平铺条目。
         * @pre 非空有效切片，同设备global，长度精确匹配。
         * @note 无返回；形状错误invalid_argument，切片越界out_of_range，数值失败overflow_error。
         * @code{.cpp}
         * a.addMatrix(0, 2, entries);
         * @endcode
         */
        void addMatrix(std::size_t firstStencil, std::size_t count, const CudaBuffer<double>& entries);
        /*!
         * @brief 稳定散加局部向量。
         *
         * @details
         * 以模板向量偏移确定输入元素数，将每份局部向量按模板自由度顺序对应到全局载荷槽。同一槽收到多份贡献时按固定局部顺序累加。
         *
         * 该操作只更新本累加器的载荷。矩阵数值可由 addMatrix
         * 在同一或不同的合法切片上分别更新。调用返回之前完成设备归约和候选校验。
         *
         * @throws std::out_of_range 切片为空或越界。
         * @throws std::invalid_argument 条目数或设备与累加器不相容。
         *
         * @param[in] firstStencil 首模板。
         * @param[in] count 模板数。
         * @param[in] entries 设备平铺条目。
         * @pre 同addMatrix，按局部向量序。
         * @note 无返回；参数或数值校验失败保留旧状态。
         * @code{.cpp}
         * a.addVector(0, 2, entries);
         * @endcode
         */
        void addVector(std::size_t firstStencil, std::size_t count, const CudaBuffer<double>& entries);
        /*!
         * @brief 只读矩阵，无参数无前提。
         * @return 借用矩阵。
         * @code{.cpp}
         * auto& m = a.matrix();
         * @endcode
         */
        [[nodiscard]] const Matrix& matrix() const noexcept { return matrix_; }
        /*!
         * @brief 只读载荷，无参数无前提。
         * @return 借用向量。
         * @code{.cpp}
         * auto& f = a.load();
         * @endcode
         */
        [[nodiscard]] const Vector<double>& load() const noexcept { return load_; }
        /*!
         * @brief 接管结果并结束累加；无参数。
         *
         * @details 将当前累加器中的 CSR
         * 矩阵和右端向量移动到返回对象。该操作适用于结束一次组装并把设备结果交给系统构造器。
         *
         * 调用须通过右值表达式进行。移出后原对象可以析构，后续组装应建立新的累加器，设备执行计划仍可由其他共享者复用。
         *
         * @pre 外部访问已同步。
         * @return 完整拥有结果；来源只可析构或赋值。
         * @code{.cpp}
         * auto v = std::move(a).release();
         * @endcode
         */
        [[nodiscard]] AssemblyValues release() && { return {std::move(matrix_), std::move(load_)}; }

    private:
        /*!
         * @brief 实施一种切片散加。
         * @param[in] first 首模板。
         * @param[in] count 数量。
         * @param[in] entries 输入。
         * @param[in] matrix 是否方阵。
         * @pre 输入合法。
         * @note 无返回，提交前校验失败保留原结果。
         * @code{.cpp}
         * add(0, 1, b, true);
         * @endcode
         */
        void add(std::size_t first, std::size_t count, const CudaBuffer<double>& entries, bool matrix);
        std::shared_ptr<const AssemblyPlan> plan_; //!< 共享只读符号计划。
        std::shared_ptr<detail::DeviceAssemblyPlan> execution_; //!< 同源有界映射缓存。
        Matrix matrix_; //!< 当前设备矩阵。
        Vector<double> load_; //!< 当前设备载荷。
    };
} // namespace emberfield::assembly
