/**
 * @file include/Backend/Case/Assembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组织热算例的符号组装和常量参数模型的设备数值组装。
 *
 * @details
 * 符号阶段保留活动单元与自然项的散入顺序。数值阶段按预算分批调用热积分，形成空间算子、瞬态容量和全局载荷。时变演化也复用同一符号计划。
 */
/**
 * @namespace emberfield::problem::detail
 * @brief 热运行内部时间系统缓存。
 */

#pragma once
#include <Backend/Case/GpuPreparation.cuh>
#include <Backend/FEM/Assembly/Operations.cuh>
#include <Core/DataStructure/Case/Progress.cuh>
#include <stdexcept>

/**
 * @brief 物理算例的组装适配，不承担通用稀疏运算。 */
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::ThermalAssemblyOptions
     * @brief 配置符号组装规模和设备积分批规模。
     *
     * @details
     * limits_ 供通用符号计划检查模板、自由度等全局规模。gpuLimits_ 约束设备积分的实体数及平坦数组长度。实际批长还受
     * batchElements_、剩余实体及自然项类型连续段限制。
     */
    struct ThermalAssemblyOptions {
        assembly::AssemblyLimits limits_; //!< 全局符号预算。
        thermal::GpuBatchLimits gpuLimits_; //!< 单个GPU积分批预算。
        std::size_t batchElements_{4096}; //!< 批内实体上限，受GPU数组预算进一步限制。
    };

    namespace detail {
        class ThermalAssemblyAccess;
    }

    /**
     * @class emberfield::problem::ThermalAssemblyPlan
     * @brief 共享热准备对象和可复用的符号散入计划。
     *
     * @details
     * 前 cellCount 个模板对应活动行，其后的模板对应自然项序列。符号计划用这些模板建立统一 CSR
     * 图、局部到全局写入映射和自由度连通分量。构建计划后，可对同一网格、空间及物理关联反复进行组装，也可在瞬态上下文中复用设备映射。准备对象和图的生命由共享所有权维持。
     *
     * @par 模板与数值的对应
     *
     * 设活动行数为 n，局部体项的模板编号等于活动行，编号为 j 的自然项使用模板 n +
     * j。热流模板参与统一符号图，但求值时只累加载荷。瞬态容量使用同一图，侧模板所对应的容量数值仍为零贡献。符号结构由连接关系决定，可由多次同源数值组装复用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::problem::AssembledThermalModel assembleConstantModel(
     *     std::shared_ptr<const emberfield::problem::PreparedThermalCase> prepared) {
     *     emberfield::problem::ThermalAssemblyOptions options;
     *     options.batchElements_ = 512;
     *     const auto plan = emberfield::problem::buildThermalAssemblyPlan(prepared, options);
     *     return emberfield::problem::assembleThermalModel(plan);
     * }
     * @endcode
     */
    class ThermalAssemblyPlan {
    public:
        /*!
         * @brief 查询符号计划对应的算例上下文。
         * @return 原联合准备对象的共享指针引用。
         */
        const std::shared_ptr<const PreparedThermalCase>& prepared() const noexcept { return prepared_; }

        /*!
         * @brief 查询公共符号图和散入映射。
         * @return 通用组装计划的共享指针引用。
         */
        const std::shared_ptr<const assembly::AssemblyPlan>& plan() const noexcept { return plan_; }

        /*!
         * @brief 查询构造时保存的组装配置。
         * @return 符号和设备批预算的只读引用。
         */
        const ThermalAssemblyOptions& options() const noexcept { return options_; }

    private:
        friend class detail::ThermalAssemblyAccess;
        ThermalAssemblyPlan() = default; //!< 仅工厂构建。
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 空间、几何和条件的共同所有权。
        std::shared_ptr<const assembly::AssemblyPlan> plan_; //!< 全域符号映射。
        ThermalAssemblyOptions options_; //!< 实际执行选项。
    };

    /**
     * @class emberfield::problem::AssembledThermalModel
     * @brief 持有施加规定温度前的设备矩阵和全局热载荷。
     *
     * @details
     * 常物性模型的 spatial() 是导热与对流矩阵之和。变物性演化上下文发布的 spatial()
     * 只有随当前工况确定的对流贡献，导热及热容由候选评估器建立。load()
     * 包含体源、外向热流和对流环境温度项。瞬态还携带与空间算子使用同一符号图的容量矩阵。系统构建器使用这些原始项形成稳态或时间离散系统，并另行施加约束。
     *
     * 复制模型共享只读矩阵、向量和来源。时变组装发布带参数快照的模型，后处理使用同一快照解释载荷。旧模型仍持有其组装时的矩阵和载荷，即便演化上下文后来更新了缓存。
     *
     * @par 从组装到系统
     *
     * 稳态工厂以空间项和载荷生成系统，瞬态工厂另外使用容量、实际步长及前一步温度。消元作用于派生系统，热平衡使用模型的原始矩阵与载荷计算规定温度反力。已有模型副本可通过各自的共享所有权跨组装保留。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::size_t assembledTemperatureRows(const emberfield::problem::AssembledThermalModel& model) {
     *     const auto& stiffness = model.spatial();
     *     const auto& capacity = model.capacity();
     *     if (capacity) {
     *         return capacity->rowCount();
     *     }
     *     return stiffness.rowCount();
     * }
     * @endcode
     */
    class AssembledThermalModel {
    public:
        /*!
         * @brief 查询模型的符号来源。
         * @return 热组装计划的共享指针引用。
         */
        const std::shared_ptr<const ThermalAssemblyPlan>& plan() const noexcept { return plan_; }

        /*!
         * @brief 查询数值组装携带的参数快照。
         * @return 瞬态演化快照的共享指针引用，常量工厂的结果为空。
         */
        const std::shared_ptr<const EvaluatedThermalState>& parameters() const noexcept { return parameters_; }

        /*!
         * @brief 查询未消元的空间算子。
         * @return 导热与对流矩阵和的只读设备引用。
         * @throws std::logic_error 模型已经移出。
         */
        const assembly::Matrix& spatial() const {
            if (!spatial_) {
                throw std::logic_error("热模型已移动");
            }
            return *spatial_;
        }

        /*!
         * @brief 查询模型的容量项。
         * @return 瞬态一致容量矩阵的只读引用，稳态为空。
         * @throws std::logic_error 模型已经移出。
         */
        const std::optional<assembly::Matrix>& capacity() const {
            if (!capacity_) {
                throw std::logic_error("热模型已移动");
            }
            return *capacity_;
        }

        /*!
         * @brief 查询未消元的全局载荷。
         * @return 体源与自然边界合计载荷的只读设备引用。
         * @throws std::logic_error 模型已经移出。
         */
        const Vector<double>& load() const {
            if (!load_) {
                throw std::logic_error("热模型已移动");
            }
            return *load_;
        }

    private:
        friend class detail::ThermalAssemblyAccess;
        friend class ThermalEvolutionContext;
        AssembledThermalModel() = default; //!< 工厂候选。
        std::shared_ptr<const ThermalAssemblyPlan> plan_; //!< 来源共同所有权。
        std::shared_ptr<const assembly::Matrix> spatial_; //!< 未消元导热与对流之和，快照共享。
        std::shared_ptr<const std::optional<assembly::Matrix>> capacity_; //!< 固定一致容量，快照共享。
        std::shared_ptr<const Vector<double>> load_; //!< 当前完整外载荷。
        std::shared_ptr<const EvaluatedThermalState> parameters_; //!< 动态来源快照，静态模型为空。
    };

    /*!
     * @brief 按准备空间建立热矩阵与载荷的符号组装计划。
     *
     * @details
     * 预检上下文、批预算、模板总数和单体积分所需的标量容量。之后按活动行提取局部到全局自由度表，按自然项顺序追加侧迹模板，保留侧模板基址为活动行数。通用符号工厂据此建立
     * CSR 结构和散入映射。计划持有准备对象与选项，供后续数值工厂使用。
     *
     * @par 资源与返回状态
     *
     * 模板计数预检包含每条自然项，即使两个自然项共用同一侧也分别计数。统一 CSR
     * 结构会归并相同全局坐标，局部模板仍保持独立散入映射。因此模板数、CSR
     * 非零项上限以及批内标量上限有各自的含义。这里返回只读符号计划，设备数值累加器由后续工厂建立。
     *
     * @param[in] prepared 非空联合准备对象。
     * @param[in] options 全局符号与局部设备积分预算。
     * @return 只读共享计划。
     * @throws std::invalid_argument 输入为空或资源配置非法。
     * @throws std::length_error 模板数、符号规模或最小积分批超出预算。
     * @see ThermalAssemblyPlan
     */
    [[nodiscard]] std::shared_ptr<const ThermalAssemblyPlan>
    buildThermalAssemblyPlan(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {});
    /*!
     * @brief 组装常量参数模型，使用空进度观察者。
     *
     * @details
     * 通过带观察者的重载执行相同的批积分和设备散入。时变算例使用 ThermalEvolutionContext 组装指定时刻。
     *
     * @param[in] plan 非空的热组装计划。
     * @return 持有设备空间算子、载荷和可选容量的模型。
     * @throws std::invalid_argument 计划为空，或定义含时变工况或需要候选取样的材料。
     * @see ThermalAssemblyPlan
     */
    [[nodiscard]] AssembledThermalModel assembleThermalModel(std::shared_ptr<const ThermalAssemblyPlan> plan);
    /*!
     * @brief 执行常量参数体项与自然侧项的批积分和全局设备组装。
     *
     * @details
     * 先检查模型适合常量取样。体批按模板行连续推进，将导热和源载荷散入空间累加器，瞬态容量写入独立累加器。侧批在预算内按相邻同类条件切分，热流只写载荷，对流同时写空间矩阵和载荷。体源及侧项均使用符号计划的固定映射。
     *
     * 观察者接收体和侧的初始总量与已完成批计数，正常结束时退出侧进度。全部累加完成后才返回拥有数值的结果。规定温度在构建最终线性系统时施加。
     *
     * @par 数值资源和进度
     *
     * 每次调用创建本次组装的空间累加器，瞬态另建独立容量累加器。局部矩阵对应的 CSR
     * 目标槽由符号计划确定，批贡献从设备缓冲直接散入。进度计数以已完成散入的活动行或自然项为单位。若批积分或散入失败，调用不发布数值模型，调用方仍持有原符号计划。
     *
     * @param[in] plan 非空热组装计划。
     * @param[in,out] observer 可空进度观察者，借用至调用返回。
     * @return 同源空间算子、载荷和瞬态容量模型。
     * @throws std::invalid_argument 计划为空，或算例含时变工况或需要候选取样的材料。
     * @throws fem::EvaluationError 局部积分失败。
     * @throws CudaError 设备资源或数值组装失败。
     * @see buildThermalAssemblyPlan
     */
    [[nodiscard]] AssembledThermalModel assembleThermalModel(std::shared_ptr<const ThermalAssemblyPlan> plan,
                                                             ProgressObserver* observer);
} // namespace emberfield::problem
