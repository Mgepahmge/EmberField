/**
 * @file include/Backend/Case/Temporal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备瞬态热演化计划并管理时间游标和组装缓存。
 *
 * @details
 * 演化计划从场定义收集时间事件，各时刻采样源、边界及规定温度。数值上下文在参数相同的连续时间步复用不变的导热、容量和其他已组装组件。
 *
 * 游标区分候选和接受后的时间状态，系统缓存切换步长或矩阵版本时更新后向 Euler
 * 计划。调用方可根据状态机边界控制何时提交历史。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Case/System.cuh>
#include <Core/DataStructure/Thermal/Time.cuh>
#include <memory>
#include <stdexcept>

/**
 * @brief 时变物理参数的独立求值、组装及时间调度。
 */
namespace emberfield::problem {
    /**
     * @class emberfield::problem::ThermalEvolutionPlan
     * @brief 保存时变热传导的共享符号计划和分割事件。
     *
     * @details
     * 计划持有准备后的物理定义、组装计划以及由 Core
     * 在配置时间区间内提取并去重的场事件。数值工作区、时间游标和已接受历史分别由各自的运行对象管理。
     *
     * 同一个计划可供参数快照和演化上下文复用。生成的数组沿算例定义顺序排列，以支持计算组件检测数值变化。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto plan = buildThermalEvolutionPlan(prepared);
     * ThermalTimeCursor cursor(plan);
     * if (auto step = cursor.peek()) {
     *     const auto parameters = evaluateThermalState(plan, step->end_);
     * }
     * @endcode
     */
    class ThermalEvolutionPlan {
    public:
        /*!
         * @brief 原组装计划，无参数无前提。
         * @return 共享只读计划。
         * @code{.cpp}
         * auto p = plan.assemblyPlan();
         * @endcode
         */
        const std::shared_ptr<const ThermalAssemblyPlan>& assemblyPlan() const noexcept { return assemblyPlan_; }
        /*!
         * @brief 区间内去重事件，无参数无前提。
         * @return 借用排序数组。
         * @code{.cpp}
         * auto e = plan.events();
         * @endcode
         */
        const std::vector<double>& events() const noexcept { return events_; }

    private:
        ThermalEvolutionPlan() = default; //!< 仅工厂构造合法计划。
        friend std::shared_ptr<const ThermalEvolutionPlan>
            buildThermalEvolutionPlan(std::shared_ptr<const PreparedThermalCase>, ThermalAssemblyOptions);
        std::shared_ptr<const ThermalAssemblyPlan> assemblyPlan_; //!< 全部固定离散关联。
        std::vector<double> events_; //!< 闭区间内时间表节点。
    };
    /*!
     * @brief 为瞬态算例保存符号组装和时间事件。
     *
     * @details
     * 检查准备对象和时间配置，再建立同源热组装计划。Core 遍历体源和边界标量场，
     * 提取配置时间区间内的时间表节点。Backend 将排序去重后的事件与组装计划一并保存在共享对象中。
     *
     * 计划只读共享，并确定所有运行期快照的来源身份。各执行上下文分别持有数值与游标状态。
     * @param[in] prepared 已准备上下文。
     * @param[in] options 组装预算。
     * @pre prepared 指向已成功准备的瞬态算例。
     * @return 共享只读演化计划。快照和游标可共享其事件与符号组装数据。
     * @throws std::invalid_argument 准备对象为空、缺少时间配置或组装选项无效。
     * @see emberfield::algorithms::thermal::collectTimeEvents
     *
     * @code{.cpp}
     * // prepared 来自已成功准备的瞬态算例。
     * const auto plan = buildThermalEvolutionPlan(prepared);
     * ThermalTimeCursor cursor(plan);
     * if (const auto candidate = cursor.peek()) {
     *     const auto state = evaluateThermalState(plan, candidate->end_);
     *     // 在候选终点使用采样状态组装，待该步成功后再接受候选。
     * }
     * @endcode
     */
    std::shared_ptr<const ThermalEvolutionPlan>
    buildThermalEvolutionPlan(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {});
    /**
     * @class emberfield::problem::EvaluatedThermalState
     * @brief 持有某个演化时刻的有序热物理参数。
     *
     * @details
     * sources_ 按体源定义索引，primary_ 与 ambient_ 按原边界定义索引解释。constraints_ 使用规范的唯一规定自由度顺序，
     * 经过同一自由度多来源一致性检查。
     *
     * 对象拥有采样数组并共享源计划。矩阵与载荷组装将它作为不可变输入，可缓存本次样本与下一时刻比较以复用未变化组件。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto parameters = evaluateThermalState(plan, time);
     * const auto& imposed = parameters.constraints();
     * @endcode
     */
    class EvaluatedThermalState {
    public:
        /*!
         * @brief 所属计划，无参数无前提。
         * @return 共享计划。
         * @code{.cpp}
         * auto p = s.plan();
         * @endcode
         */
        const std::shared_ptr<const ThermalEvolutionPlan>& plan() const noexcept { return plan_; }
        /*!
         * @brief 绝对秒数，无参数无前提。
         * @return 有限时刻。
         * @code{.cpp}
         * auto t = s.time();
         * @endcode
         */
        double time() const noexcept { return time_; }
        /*!
         * @brief 每源定义Q，无参数无前提。
         * @return 借用数组。
         * @code{.cpp}
         * auto q = s.sources();
         * @endcode
         */
        const std::vector<double>& sources() const noexcept { return sources_; }
        /*!
         * @brief 每边界定义的q或h，无参数无前提。
         * @return 借用数组，温度边界槽为0。
         * @code{.cpp}
         * auto h = s.primary();
         * @endcode
         */
        const std::vector<double>& primary() const noexcept { return primary_; }
        /*!
         * @brief 每边界定义T∞，无参数无前提。
         * @return 借用数组，非对流槽为0。
         * @code{.cpp}
         * auto t = s.ambient();
         * @endcode
         */
        const std::vector<double>& ambient() const noexcept { return ambient_; }
        /*!
         * @brief 唯一DOF顺序的g，无参数无前提。
         * @return 借用数组。
         * @code{.cpp}
         * auto g = s.constraints();
         * @endcode
         */
        const std::vector<double>& constraints() const noexcept { return constraints_; }

    private:
        EvaluatedThermalState() = default; //!< 仅完整求值工厂构造。
        friend EvaluatedThermalState evaluateThermalState(std::shared_ptr<const ThermalEvolutionPlan>, double);
        std::shared_ptr<const ThermalEvolutionPlan> plan_; //!< 来源所有权。
        double time_{}; //!< 快照时刻。
        std::vector<double> sources_, //!< 体热源在当前时刻的值。
            primary_, //!< 当前边界条件的主参数。
            ambient_, //!< 对流环境温度。
            constraints_; //!< 当前规定温度。
    };
    /*!
     * @brief 为某个演化计划生成一次物理参数快照。
     *
     * @details
     * 验证指定时刻在计划时间窗内，采样体源、热流、对流系数和环境温度。再按规定温度来源分组校验同一 DOF
     * 的各值并生成唯一向量。
     *
     * 快照保留计划所有权、时刻和定义索引对齐的数据。组装上下文可以据快照比较与前一次的数值变化，决定哪些组件需要重新计算。
     * @param[in] plan 固定计划。
     * @param[in] time 绝对秒数。
     * @pre 来源合法且时间在运行区间。
     * @return 完整快照；参数/数值错误异常传播。
     *
     * @code{.cpp}
     * auto s = evaluateThermalState(plan, .1);
     * @endcode
     */
    EvaluatedThermalState evaluateThermalState(std::shared_ptr<const ThermalEvolutionPlan> plan, double time);
    /**
     * @class emberfield::problem::ThermalNumericState
     * @brief 数值模型与对应物理快照的不可分割组合。
     * @details 共享不可变S/M/f与精确参数身份，生命周期可超过创建它的上下文。
     * 后续组装不会改变旧状态；保留多个旧状态可能额外保留设备数值资源。
     * matrixRevision只在同一上下文内标识S版本，不能跨实例比较；dt不属于该版本。
     * @code{.cpp}
     * auto n = assembleThermalState(context, state);
     * @endcode
     */
    class ThermalNumericState {
    public:
        /*!
         * @brief 同时刻模型，无参数无前提。
         * @return 借用不可变模型。
         * @code{.cpp}
         * auto& m = n.model();
         * @endcode
         */
        const AssembledThermalModel& model() const {
            if (!model_) {
                throw std::logic_error("数值状态已移动");
            }
            return *model_;
        }
        /*!
         * @brief 对应快照，无参数无前提。
         * @return 借用不可变参数。
         * @code{.cpp}
         * auto& s = n.parameters();
         * @endcode
         */
        const EvaluatedThermalState& parameters() const {
            if (!parameters_) {
                throw std::logic_error("数值状态已移动");
            }
            return *parameters_;
        }
        /*!
         * @brief 空间矩阵版本，无参数无前提。
         * @return 同上下文内可比版本。
         * @code{.cpp}
         * auto r = n.matrixRevision();
         * @endcode
         */
        std::size_t matrixRevision() const noexcept { return matrixRevision_; }

    private:
        ThermalNumericState() = default; //!< 仅上下文发布完整状态。
        friend class ThermalEvolutionContext;
        std::shared_ptr<const AssembledThermalModel> model_; //!< 当前S/M/f不可变资源。
        std::shared_ptr<const EvaluatedThermalState> parameters_; //!< 精确对应参数。
        std::size_t matrixRevision_{}; //!< S版本，不包含dt。
    };
    /**
     * @class emberfield::problem::ThermalEvolutionContext
     * @brief 拥有瞬态热装配的设备执行计划与跨步数值缓存。
     *
     * @details
     * 构造时在当前设备固定装配映射，并一次性按批次积分导热与热容量。后续输入同一计划在指定时刻的参数，分别复用或更新体热源、通量、对流载荷与空间矩阵。
     * 矩阵修订号随对流系数导致的重建而更新，可供时间步系统和求解器判断是否复用已有资源。
     *
     * 上下文拥有可变缓存，可移动且由单次运行独占。返回的数值状态通过共享只读对象保持其参数、矩阵和载荷，后续装配可替换上下文缓存，同一旧状态仍可供结果评估。
     * 装配失败时已提交的数值缓存保留，先前的观察器回调仍可能已被触发。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto plan = buildThermalEvolutionPlan(prepared, options);
     * ThermalEvolutionContext context(plan);
     * const auto state = evaluateThermalState(plan, time);
     * const auto numeric = context.assemble(state);
     * @endcode
     */
    class ThermalEvolutionContext {
    public:
        /*!
         * @brief 创建固定资源。
         *
         * @details
         * 使用默认的空进度观察器建立设备缓存。构造时解析起点参数，对固定的导热和热容量项做一次批量积分与稀疏装配。
         *
         * 计划的共享所有权保持网格、条件及执行布局有效。之后在创建时的设备上用同一计划的参数快照调用 assemble。
         *
         * @throws std::invalid_argument 演化计划为空。
         *
         * @param[in] plan 来源计划。
         * @pre 当前设备可用。
         * @note 无返回值，资源/参数异常传播。
         * @code{.cpp}
         * ThermalEvolutionContext c(plan);
         * @endcode
         */
        explicit ThermalEvolutionContext(std::shared_ptr<const ThermalEvolutionPlan> plan);
        /*!
         * @brief 创建可观察固定资源。
         *
         * @details
         * 建立目标设备上的装配执行计划，按批计算固定的导热矩阵与热容量矩阵。观察器在批处理开始和各批完成时接收单元进度，有时变条件更新时还可能收到后续装配事件。
         *
         * 观察器是可空借用。构造完成后本对象持有固定装配资源，并在之后的装配调用中维护数值缓存。调用方保持观察器的生命周期覆盖其使用。
         *
         * @throws std::invalid_argument 演化计划为空。
         * @throws CudaError 设备查询或运行时操作失败。
         *
         * @param[in] plan 来源计划。
         * @param[in,out] observer 借用批观察者。
         * @pre 同原构造，观察者存活覆盖上下文。
         * @note 无返回值，异常同原构造。
         * @code{.cpp}
         * ThermalEvolutionContext c(plan, &observer);
         * @endcode
         */
        ThermalEvolutionContext(std::shared_ptr<const ThermalEvolutionPlan> plan, ProgressObserver* observer);
        ~ThermalEvolutionContext(); //!< RAII释放资源。
        ThermalEvolutionContext(ThermalEvolutionContext&&) noexcept; //!< 移动所有权。
        ThermalEvolutionContext& operator=(ThermalEvolutionContext&&) noexcept; //!< 移动所有权。
        ThermalEvolutionContext(const ThermalEvolutionContext&) = delete; //!< 不复制可变缓存。
        ThermalEvolutionContext& operator=(const ThermalEvolutionContext&) = delete; //!< 不复制可变缓存。
        /*!
         * @brief 根据时刻参数更新并发布同源数值装配状态。
         *
         * @details
         * 验证输入来自同一计划并核对当前 CUDA
         * 设备。按分量比较参数与上次成功装配的值，仅重算发生变化的载荷分项。对流系数变化时重建空间矩阵并递增修订号，
         * 单独改变环境温度时空间矩阵仍可复用。
         *
         * 新的矩阵、载荷和参数先保存在局部状态。组合、校验和快照建立全部成功后才更新上下文缓存。返回结果由共享只读资源支撑，可用于组建时间步系统或进行后处理。
         * @param[in] state 由上下文关联的演化计划求得的当前时刻参数。
         * @pre 上下文未被移动，当前设备与创建时一致。
         * @return 包含参数、装配模型及空间矩阵修订号的只读数值状态。
         * @throws std::invalid_argument 输入与上下文计划不匹配。
         * @throws std::overflow_error 空间矩阵修订号耗尽。
         *
         * @code{.cpp}
         * const auto parameters = evaluateThermalState(plan, time);
         * const auto numeric = context.assemble(parameters);
         * @endcode
         */
        ThermalNumericState assemble(const EvaluatedThermalState& state);

    private:
        struct Impl; //!< 内部资源与分类依赖。
        std::unique_ptr<Impl> impl_; //!< 独占缓存。
    };
    /*!
     * @brief 通过既有演化上下文装配目标时刻。
     *
     * @details
     * 把时刻参数交给关联的设备上下文，使调用者能将参数求值、数值装配和求解分开组织。上一次成功装配的快照用于比较变化，固定导热、热容量和稀疏组装映射继续复用。
     *
     * 返回对象保留本时刻的只读模型和参数，并记录矩阵修订号。装配成功后上下文以该时刻作为之后更新的比较基准。
     * @param[in,out] context 独占本次运行且保有固定装配资源的演化上下文。
     * @param[in] state 同一计划求得的时刻参数。
     * @pre 调用线程已选择上下文的设备。
     * @return 对应时刻的数值状态。
     * @throws std::invalid_argument 参数来自不同计划或上下文已失效。
     *
     * @code{.cpp}
     * auto numeric = assembleThermalState(context, evaluateThermalState(plan, time));
     * @endcode
     */
    inline ThermalNumericState assembleThermalState(ThermalEvolutionContext& context,
                                                    const EvaluatedThermalState& state) {
        return context.assemble(state);
    }
    /**
     * @class emberfield::problem::ThermalTimeCursor
     * @brief 查询、验证并接受同一计划中的候选时间步。
     *
     * @details
     * 构造时在复制状态上预演，得到分割后的总工作步数。peek 将名义终点和下一分割事件比较并返回候选；accept
     * 验证候选与当前状态一致后推进时间、 步数和事件位置。
     *
     * 游标持有计划并独立拥有自己的状态。已求解的温度和结果发布由调用者负责，实际接受可以安排在候选结果被消费者确认之后。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * // plan 来自已准备的瞬态算例。solveAndConsume 是调用者提供的回调。
     * ThermalTimeCursor cursor(plan);
     * while (const auto candidate = cursor.peek()) {
     *     // 回调求解实际区间并发布结果，成功时返回 true。
     *     if (!solveAndConsume(*candidate)) {
     *         break;
     *     }
     *     cursor.accept(*candidate);
     * }
     * @endcode
     */
    class ThermalTimeCursor {
    public:
        /*!
         * @brief 校验并预检步数。
         *
         * @details
         * 从演化计划取得区间和已排序的事件时间。Core 计算起始游标状态，再以实际推进规则预演步进，
         * 得到经过事件分割和末步裁剪的步数。Backend 持有初始游标、计数和共享计划。
         *
         * 预演不消耗实际游标状态。运行期间用 peek 取得候选，用 accept
         * 在候选求解和后处理均成功后推进；发生失败时可保持上一接受时刻。
         *
         * @param[in] plan 来源。
         * @pre 非空瞬态。
         * @note 无返回；超maxSteps抛length_error，停滞抛overflow_error。
         * @code{.cpp}
         * ThermalTimeCursor c(p);
         * @endcode
         */
        explicit ThermalTimeCursor(std::shared_ptr<const ThermalEvolutionPlan> plan);
        /*!
         * @brief 查看下一步，无参数无前提。
         * @return 步或终点空值，不推进。
         * @code{.cpp}
         * auto s = cursor.peek();
         * @endcode
         */
        std::optional<TimeStep> peek() const;
        /*!
         * @brief 接受精确候选。
         *
         * @details
         * 以当前游标重新取得下一时间段，并核对传入候选的身份与时间字段。成功后更新已完成步数与当前时刻，同时处理被越过的日程事件。
         *
         * 接受同一候选后，之前保存的步记录仍可用于结果标记。下一次 peek 返回新的候选；过期候选不可重复提交。
         *
         * @throws std::invalid_argument 传入记录与当前候选不一致。
         *
         * @param[in] step peek返回步。
         * @pre 未发生其他推进。
         * @note 无返回；错配invalid_argument。
         * @code{.cpp}
         * cursor.accept(step);
         * @endcode
         */
        void accept(const TimeStep& step);
        /*!
         * @brief 预计实际步数，无参数无前提。
         * @return 预检步数。
         * @code{.cpp}
         * auto n = c.plannedSteps();
         * @endcode
         */
        std::size_t plannedSteps() const noexcept { return planned_; }

    private:
        std::shared_ptr<const ThermalEvolutionPlan> plan_; //!< 事件所有权。
        ThermalScheduleState state_; //!< 借用算法推进的独立状态。
        std::size_t planned_{}; //!< 预检实际步数。
    };
    /*!
     * @brief 基于已接受的温度历史构造静态系数瞬态系统。
     *
     * @details
     * 要求容量存在，检查锚点及历史温度与空间、规定值相容。使用实际时间步长生成后向 Euler
     * 矩阵和历史载荷，再对本步规定值作消元。
     *
     * 历史温度由调用者持有。返回系统可以独立传给求解器，新温度何时成为历史由上层会话决定。
     * @param[in] numeric 当前模型参数。
     * @param[in] previous 原历史温度。
     * @param[in] previousState 历史参数。
     * @param[in] step 实际时间区间。
     * @pre 全部同源、同设备、时间精确匹配。
     * @return 已对称消元A/b；错误异常传播。
     *
     * @code{.cpp}
     * auto a = buildThermalStepSystem(n, old, oldState, step);
     * @endcode
     */
    systems::LinearSystem buildThermalStepSystem(const ThermalNumericState& numeric, const Vector<double>& previous,
                                                 const EvaluatedThermalState& previousState, const TimeStep& step);
} // namespace emberfield::problem
