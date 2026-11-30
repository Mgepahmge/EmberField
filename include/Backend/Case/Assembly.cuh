/**
 * @file include/Backend/Case/Assembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备热传导全局组装计划并生成未消元模型。
 *
 * @details 按有限元空间的体单元和自然边界项建立有序模板，再由 FEM 符号组装确定 CSR 结构及局部条目到全局槽的映射。
 * 数值组装按工作预算处理体积分与侧积分批次，将导热、对流、容量及外载荷写入对应的全局存储。
 *
 * 计划引用同一准备上下文，矩阵和载荷由每次组装结果持有。稳态模型省略容量，时变模型通过演化上下文提供参数快照及数值版本。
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
     * @brief 有界流式组装选项。
     * @code{.cpp}
     * ThermalAssemblyOptions o;
     * o.batchElements_ = 256;
     * @endcode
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
     * @brief 保存由同一热准备对象派生的可复用符号计划。
     *
     * @details
     * 计划把体单元行和自然侧行按数值装配需要的顺序连成统一模板。多个局部矩阵或载荷条目可以指向同一全局槽，实际合并由累加器按该计划执行。
     *
     * 对象持有准备结果及 FEM
     * 符号计划的共享所有权。构造成功后可以被多个独立数值阶段借用；需要更换空间编号、模板顺序或工作预算时构造新计划。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto plan = buildThermalAssemblyPlan(prepared);
     * auto model = assembleThermalModel(plan);
     * @endcode
     */
    class ThermalAssemblyPlan {
    public:
        /*!
         * @brief 准备上下文，无参数无额外前提。
         * @return 共享只读对象。
         * @code{.cpp}
         * auto p = a.prepared();
         * @endcode
         */
        const std::shared_ptr<const PreparedThermalCase>& prepared() const noexcept { return prepared_; }
        /*!
         * @brief 符号计划，无参数无额外前提。
         * @return 共享只读对象。
         * @code{.cpp}
         * auto p = a.plan();
         * @endcode
         */
        const std::shared_ptr<const assembly::AssemblyPlan>& plan() const noexcept { return plan_; }
        /*!
         * @brief 批与预算选项，无参数无额外前提。
         * @return 只读引用。
         * @code{.cpp}
         * auto o = a.options();
         * @endcode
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
     * @brief 拥有未消元的全局热传导模型。
     *
     * @details
     * spatial 是导热和对流共同贡献的空间算子。瞬态情况下 capacity 保存一致容量，load 存放包含自然侧及体源的外载荷。
     * 一次组装的矩阵和向量与同一符号计划对齐，时变对象另保留参数快照。
     *
     * 上层可在不破坏原组装结果的前提下构造带约束的线性系统。热平衡使用原模型和实际温度，按需取回未消元反力。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto model = assembleThermalModel(plan);
     * auto system = buildThermalSteadySystem(model);
     * @endcode
     */
    class AssembledThermalModel {
    public:
        /*!
         * @brief 来源计划，无参数无额外前提。
         * @return 共享只读对象。
         * @code{.cpp}
         * auto p = m.plan();
         * @endcode
         */
        const std::shared_ptr<const ThermalAssemblyPlan>& plan() const noexcept { return plan_; }
        /*!
         * @brief 数值来源快照；无参数无前提。
         * @return 静态模型为空，动态模型持有精确参数身份。
         * @code{.cpp}
         * auto p = m.parameters();
         * @endcode
         */
        const std::shared_ptr<const EvaluatedThermalState>& parameters() const noexcept { return parameters_; }
        /*!
         * @brief 空间矩阵，无参数无额外前提。
         * @return S的只读引用。
         * @code{.cpp}
         * auto& s = m.spatial();
         * @endcode
         */
        const assembly::Matrix& spatial() const {
            if (!spatial_) {
                throw std::logic_error("热模型已移动");
            }
            return *spatial_;
        }
        /*!
         * @brief 一致容量，无参数无额外前提。
         * @return 瞬态有值。
         * @code{.cpp}
         * auto& c = m.capacity();
         * @endcode
         */
        const std::optional<assembly::Matrix>& capacity() const {
            if (!capacity_) {
                throw std::logic_error("热模型已移动");
            }
            return *capacity_;
        }
        /*!
         * @brief 完整载荷，无参数无额外前提。
         * @return f的只读引用。
         * @code{.cpp}
         * auto& f = m.load();
         * @endcode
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
     * @brief 构造热模型的全局符号映射并保存其来源。
     *
     * @details
     * 从已准备空间收集每个体单元的有序全局 DOF，再按自然项的迹顺序追加侧模板。FEM 组装计划建立完整 CSR
     * 模式和确定性的局部槽， 并为热系统检查准备连通分量标签。
     *
     * 计划共享准备对象及规范编号，任务随后可以用同一映射组装不同时间的系数。改变活动域或模板顺序时应使用重新准备的符号计划。
     * @param[in] prepared 已成功准备的上下文。
     * @param[in] options 正预算及批大小。
     * @pre 网格和绑定对象不经可变别名修改。
     * @return 共享只读计划。
     * @throws std::invalid_argument 空上下文或非法选项；计数超限length_error，资源异常传播。
     *
     * @code{.cpp}
     * auto plan = buildThermalAssemblyPlan(prepared);
     * auto model = assembleThermalModel(plan);
     * @endcode
     */
    [[nodiscard]] std::shared_ptr<const ThermalAssemblyPlan>
    buildThermalAssemblyPlan(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {});
    /*!
     * @brief 在固定符号计划上组装未消元的热传导模型。
     *
     * @details
     * 按设备及批次预算分别形成体导热、容量和体源贡献，再处理按自然侧模板映射的通量与对流。共享的累加映射把局部结果归并到空间矩阵和载荷；
     * 瞬态模型另外保存一致容量。
     *
     * 返回值提供独立未消元候选，便于后续检查分量及施加规定温度。带观察者的重载在已知批处理阶段同步报告进度，数值异常会阻止候选发布。
     * @param[in] plan 成功的符号计划。
     * @pre 当前CUDA设备有效且来源不变；所有源和边界为常量。
     * @return 只读共享S/M/f的模型，只在全部成功后发布；时变算例使用演化上下文。
     * @throws std::invalid_argument 空计划；积分、数值和CUDA异常传播。
     *
     * @code{.cpp}
     * auto model = assembleThermalModel(plan);
     * @endcode
     */
    [[nodiscard]] AssembledThermalModel assembleThermalModel(std::shared_ptr<const ThermalAssemblyPlan> plan);
    /*!
     * @brief 在固定符号计划上组装未消元的热传导模型。
     *
     * @details
     * 按设备及批次预算分别形成体导热、容量和体源贡献，再处理按自然侧模板映射的通量与对流。共享的累加映射把局部结果归并到空间矩阵和载荷；
     * 瞬态模型另外保存一致容量。
     *
     * 返回值提供独立未消元候选，便于后续检查分量及施加规定温度。带观察者的重载在已知批处理阶段同步报告进度，数值异常会阻止候选发布。
     * @param[in] plan 符号计划。
     * @param[in,out] observer 可空借用观察者。
     * @pre 同原重载，观察者存活覆盖调用。
     * @return 完整热模型，数值流程不变。
     *
     * @code{.cpp}
     * auto m = assembleThermalModel(plan, &observer);
     * @endcode
     */
    [[nodiscard]] AssembledThermalModel assembleThermalModel(std::shared_ptr<const ThermalAssemblyPlan> plan,
                                                             ProgressObserver* observer);
} // namespace emberfield::problem
