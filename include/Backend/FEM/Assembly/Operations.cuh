/**
 * @file include/Backend/FEM/Assembly/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 按符号模板将局部设备数值累加到全局 CSR 与载荷。
 *
 * @details
 * AssemblyAccumulator 持有一次组装的输出，DeviceAssemblyPlan 管理可共享的设备映射和工作区。Core
 * 依据映射归约同槽贡献，校验整批候选后更新目标。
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
     * @brief 拥有从累加器移出的设备矩阵与载荷。
     *
     * @details
     * matrix_ 和 load_
     * 使用同一符号计划的全局自由度编号。未写入的数值保持零。移出操作保留实际已累加的结果，由调用方决定本次数值组装涵盖哪些模板。
     */
    struct AssemblyValues {
        Matrix matrix_; //!< 全局矩阵所有权。
        Vector<double> load_; //!< 全局载荷所有权。
    };

    class AssemblyAccumulator;

    namespace detail {
        /**
         * @class emberfield::assembly::detail::DeviceAssemblyPlan
         * @brief 持有特定符号计划和设备上的散入映射缓存。
         *
         * @details
         * 首次执行切片时，从矩阵槽映射或向量模板中取得目标，按目标稳定分组，并上传段边界、目标槽和局部排列。缓存键包含起始模板、模板数和目标类型。命中时复用设备映射，预算不足时按最近使用顺序淘汰，单条映射超过驻留预算时只在本次调用中保留。
         *
         * @par 设备与共享
         * 映射预算以字节为单位，设置为零可禁用映射驻留。候选数值暂存和状态检查资源独立于映射预算，候选数组最多缓存 64
         * MiB，超过时使用单次分配。多个累加器可共享同源计划及暂存，但各自拥有矩阵和载荷，并须串行调用。设备资源由计划析构释放。
         *
         * @par 使用示例
         *
         * @code{.cpp}
         * std::size_t reuseVectorMapping(const emberfield::CudaBuffer<double>& entries) {
         *     using namespace emberfield::assembly;
         *     const std::vector<DofList> stencils{{0, 1}};
         *     const auto plan = buildAssemblyPlan(2, stencils);
         *     const auto execution = std::make_shared<detail::DeviceAssemblyPlan>(plan);
         *     AssemblyAccumulator first(plan, execution);
         *     AssemblyAccumulator second(plan, execution);
         *     first.addVector(0, 1, entries);
         *     second.addVector(0, 1, entries);
         *     return execution->cacheHits();
         * }
         * @endcode
         */
        class DeviceAssemblyPlan {
        public:
            /*!
             * @brief 绑定符号来源与当前设备，创建散入执行资源。
             *
             * @details
             * 构造时保留计划并准备设备状态存储，切片映射在首次需要时生成。映射缓存仅保存目标槽、段边界和稳定排列。预算为零时每次使用临时映射。候选数值空间按需扩充。
             *
             * @param[in] plan 非空符号组装计划。
             * @param[in] cacheBytes 可长期驻留的设备映射字节数，默认 64 MiB。
             * @throws std::invalid_argument 符号计划为空。
             * @throws CudaError 设备查询或状态存储分配失败。
             */
            explicit DeviceAssemblyPlan(std::shared_ptr<const AssemblyPlan> plan,
                                        std::size_t cacheBytes = 64ULL * 1024 * 1024);
            /*!
             * @brief 释放缓存的设备映射、数值暂存和状态存储。
             */
            ~DeviceAssemblyPlan() noexcept;
            DeviceAssemblyPlan(const DeviceAssemblyPlan&) = delete; //!< 独占可变LRU与scratch。
            DeviceAssemblyPlan& operator=(const DeviceAssemblyPlan&) = delete; //!< 不复制。
            /*!
             * @brief 查询绑定的符号计划。
             * @return 由本对象持有的共享指针引用。
             */
            const std::shared_ptr<const AssemblyPlan>& source() const noexcept;
            /*!
             * @brief 查询切片映射构建次数。
             * @return 构建计数，包含只在当前调用中使用的临时映射。
             */
            std::size_t mappingBuilds() const noexcept;
            /*!
             * @brief 查询映射缓存命中次数。
             * @return 复用已驻留设备映射的累计次数。
             */
            std::size_t cacheHits() const noexcept;

        private:
            friend class ::emberfield::assembly::AssemblyAccumulator;
            /*!
             * @brief 准备切片设备映射并归约到目标数值数组。
             *
             * @details
             * 设备端先读旧目标并写入候选，回读状态确定所有目标计算成功后才提交。本次调用同步等待提交完成。数值校验失败时保留旧目标，缓存计数和最近使用状态可能已更新。
             *
             * @param[in] first 首模板。
             * @param[in] count 模板数量。
             * @param[in] entries 按切片展开顺序借用的设备数据。
             * @param[in] matrix 为 true 时选 CSR 槽映射，否则选全局向量编号。
             * @param[in,out] output 与符号计划匹配且已初始化的设备目标数组。
             * @pre 调用者已验证切片及尺寸，独占执行资源直到返回。
             * @throws std::overflow_error 映射字节数或归约结果不可表示。
             * @throws CudaError CUDA 操作失败。
             */
            void accumulate(std::size_t first, std::size_t count, const CudaBuffer<double>& entries, bool matrix,
                            double* output);
            struct Impl; //!< 不可变映射LRU与独占next/status。
            std::unique_ptr<Impl> impl_; //!< 设备执行资源。
        };
    } // namespace detail

    /**
     * @class emberfield::assembly::AssemblyAccumulator
     * @brief 持有一次有限元数值组装的设备 CSR、载荷及散入执行资源。
     *
     * @details
     * 构造时按符号图上传 CSR
     * 结构，并将矩阵与载荷置零。每个提交范围是连续模板切片，可以分多次追加数值。矩阵和载荷分别累加，模板已有值时后续调用在其基础上追加贡献。设备映射可共享以降低重复构建开销。
     *
     * @par 数值提交和结果移出
     * 同一目标的贡献按切片中的局部条目次序归约。检查全部候选后提交，参数及数值校验失败时保留旧值。CUDA
     * 执行故障可能中断提交，此时应销毁本次数值累加状态。使用 release()
     * 将已完成的设备结果交给下游，新的组装可复用执行计划并创建新累加器。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <array>
     *
     * emberfield::assembly::AssemblyValues assembleTwoDofs() {
     *     using namespace emberfield::assembly;
     *     const std::vector<DofList> stencils{{0, 1}};
     *     const auto plan = buildAssemblyPlan(2, stencils);
     *     const std::array matrixEntries{2.0, -1.0, -1.0, 2.0};
     *     const std::array loadEntries{3.0, 4.0};
     *     const emberfield::CudaBuffer<double> matrix{std::span<const double>(matrixEntries)};
     *     const emberfield::CudaBuffer<double> load{std::span<const double>(loadEntries)};
     *
     *     AssemblyAccumulator accumulator(plan);
     *     accumulator.addMatrix(0, 1, matrix);
     *     accumulator.addVector(0, 1, load);
     *     return std::move(accumulator).release();
     * }
     * @endcode
     */
    class AssemblyAccumulator {
    public:
        /*!
         * @brief 用独立执行计划建立零值设备累加器。
         *
         * @details
         * 符号图的行偏移和列索引上传到当前设备，矩阵值与全局载荷均置零。设备切片映射按首次使用建立。构造完成后可提交矩阵与载荷切片。
         *
         * @param[in] plan 非空的只读符号计划。
         * @throws std::invalid_argument 计划为空。
         * @throws CudaError 分配、上传或初始化失败。
         */
        explicit AssemblyAccumulator(std::shared_ptr<const AssemblyPlan> plan);
        /*!
         * @brief 使用已有设备计划建立独立的零值输出。
         *
         * @details
         * 复用映射缓存及暂存区域，本次累加仍拥有自己的 CSR 和载荷。缓存来源须与 plan
         * 指向同一对象。矩阵和载荷在当前设备分配，应与执行计划所绑定设备一致。
         *
         * @param[in] plan 非空的只读符号计划。
         * @param[in] execution 同源的共享执行计划。
         * @pre 在执行计划绑定的设备上构造，对共享执行计划的使用须串行。
         * @throws std::invalid_argument 计划为空或执行计划来源错配。
         * @throws CudaError 数值输出或结构初始化失败。
         */
        AssemblyAccumulator(std::shared_ptr<const AssemblyPlan> plan,
                            std::shared_ptr<detail::DeviceAssemblyPlan> execution);
        /*!
         * @brief 同步累加连续模板切片对应的局部方阵。
         *
         * @details
         * 第 e 个模板的 m × m 方阵按行主序连续存放，模板按切片顺序拼接。第一项对应首模板，输入长度等于
         * matrixOffsets()[firstStencil + count] 与 matrixOffsets()[firstStencil] 之差。多个局部条目映射同一 CSR
         * 槽时沿局部输入顺序累计。
         *
         * 设备读取输入并向暂存写候选。状态检查成功后更新全局矩阵并等待完成。参数或数值校验失败时保留旧矩阵值。
         *
         * @param[in] firstStencil 切片首模板的零基下标。
         * @param[in] count 模板数量，须为正。
         * @param[in] entries 与累加器同设备的只读方阵条目。
         * @throws std::out_of_range 切片为空或越界。
         * @throws std::invalid_argument 输入长度或设备错配。
         * @throws std::logic_error 累加结果已移出。
         * @throws std::overflow_error 字节数或候选数值不可表示。
         * @throws CudaError 设备处理失败。
         */
        void addMatrix(std::size_t firstStencil, std::size_t count, const CudaBuffer<double>& entries);
        /*!
         * @brief 同步累加连续模板切片对应的局部载荷。
         *
         * @details
         * 长度为 m 的模板对应 m 个输入值，第 i 项写入该模板第 i 个全局编号。各模板按切片序拼接，输入长度等于
         * vectorOffsets()
         * 中两个切片端点的差。不同模板可累加到相同自由度。更新只作用于本次载荷目标，参数或候选检查失败时保留旧载荷。
         *
         * @param[in] firstStencil 首模板的零基下标。
         * @param[in] count 模板数量，须为正。
         * @param[in] entries 与累加器同设备的载荷条目。
         * @throws std::out_of_range 切片为空或越界。
         * @throws std::invalid_argument 输入长度或设备错配。
         * @throws std::logic_error 累加结果已移出。
         * @throws std::overflow_error 字节数或候选数值不可表示。
         * @throws CudaError 设备处理失败。
         */
        void addVector(std::size_t firstStencil, std::size_t count, const CudaBuffer<double>& entries);

        /*!
         * @brief 清零本次数值矩阵和载荷，保留 CSR 与散布资源。
         *
         * @details 在同一符号计划下开始新的数值装配。矩阵数值和全局载荷依次在设备上清零，
         * 行偏移、列索引、数值分配和共享执行计划可继续复用。返回时两次清零均已完成。
         * 清零过程中发生设备错误时，矩阵或载荷可能已经被改写。
         *
         * @pre 在累加器所属设备上调用，且与同一累加器及共享执行计划的读写串行。
         * @throws std::logic_error 结果已移出。
         * @throws std::invalid_argument 当前设备与矩阵存储不匹配。
         * @throws CudaError 清零失败。
         */
        void reset();

        /*!
         * @brief 查询当前累加的全局矩阵。
         * @return 本对象持有的设备矩阵引用，后续累加会更新其数值。
         */
        [[nodiscard]] const Matrix& matrix() const noexcept { return matrix_; }

        /*!
         * @brief 查询当前累加的全局载荷。
         * @return 本对象持有的设备向量引用，后续累加会更新其数据。
         */
        [[nodiscard]] const Vector<double>& load() const noexcept { return load_; }

        /*!
         * @brief 移出当前设备矩阵和载荷并结束本次累加。
         *
         * @details
         * 通过右值调用转移结果所有权，设备数据随矩阵和向量移交下游。共享执行计划仍可用于新累加器。
         *
         * @pre 所有借用设备结果的操作已经完成。
         * @return 持有当前矩阵与载荷的结果。
         */
        [[nodiscard]] AssemblyValues release() && { return {std::move(matrix_), std::move(load_)}; }

    private:
        /*!
         * @brief 校验切片、设备和输入长度后调用共享执行计划。
         * @param[in] first 首模板的零基下标。
         * @param[in] count 连续模板数量。
         * @param[in] entries 设备平铺输入。
         * @param[in] matrix 为 true 时更新矩阵，否则更新载荷。
         * @see addMatrix
         * @see addVector
         */
        void add(std::size_t first, std::size_t count, const CudaBuffer<double>& entries, bool matrix);
        std::shared_ptr<const AssemblyPlan> plan_; //!< 共享只读符号计划。
        std::shared_ptr<detail::DeviceAssemblyPlan> execution_; //!< 同源有界映射缓存。
        Matrix matrix_; //!< 当前设备矩阵。
        Vector<double> load_; //!< 当前设备载荷。
    };
} // namespace emberfield::assembly
