/**
 * @file include/Backend/Case/Temporal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理瞬态热算例的事件、参数快照和设备组装复用。
 *
 * @details
 * 演化计划固定符号映射和时变事件，游标记录已接受时刻。参数快照提供某一时刻的热源及边界值。数值上下文持有设备缓存，系统工厂用前后时刻的状态构建后向
 * Euler 系统。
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
     * @brief 共享热符号计划及有序、去重的时间事件。
     *
     * @details
     * 由瞬态准备对象构造，保留活动行和边界关联对应的组装映射。事件来自分析区间内的源及边界时间表节点。各快照、游标和数值上下文共享计划身份，各自拥有取样结果、调度位置或缓存。改变原算例时应构建新计划。
     *
     * 事件来源含规定温度、热流、传热系数、环境温度及体源的时间表节点。包含端点的去重序列可供查询，游标从严格晚于起点的首个事件开始使用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::size_t countScheduledSteps(std::shared_ptr<const emberfield::problem::PreparedThermalCase> prepared) {
     *     const auto plan = emberfield::problem::buildThermalEvolutionPlan(prepared);
     *     const emberfield::problem::ThermalTimeCursor cursor(plan);
     *     return cursor.plannedSteps();
     * }
     * @endcode
     */
    class ThermalEvolutionPlan {
    public:
        /*!
         * @brief 查询演化计划的符号来源。
         * @return 热组装计划的共享指针引用。
         */
        const std::shared_ptr<const ThermalAssemblyPlan>& assemblyPlan() const noexcept { return assemblyPlan_; }
        /*!
         * @brief 查询可用于切分时间步的事件。
         * @return 分析闭区间内升序去重的秒值数组引用。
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
     * @brief 为瞬态算例建立符号映射和时间步切分事件。
     *
     * @details
     * 先生成体和侧的组装计划，再从时变源及边界表收集分析区间内的节点，排序去重。游标将这些事件与名义步长网格及终点共同用于调度。
     *
     * @param[in] prepared 非空瞬态准备对象。
     * @param[in] options 符号规模及设备积分预算。
     * @return 可共享的只读演化计划。
     * @throws std::invalid_argument 输入为空、缺少时间设置或组装选项非法。
     * @throws std::length_error 符号规模或最小积分批超过预算。
     */
    std::shared_ptr<const ThermalEvolutionPlan>
    buildThermalEvolutionPlan(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {});
    /**
     * @class emberfield::problem::EvaluatedThermalState
     * @brief 拥有时刻参数和计划来源。
     *
     * @details
     * sources() 依源定义排列，primary() 和 ambient() 依边界定义排列。constraints()
     * 按准备阶段的受约束自由度顺序保存归并温度。各数组由快照按值持有，计划按共享所有权保留以供来源核对。
     */
    class EvaluatedThermalState {
    public:
        /*!
         * @brief 查询快照所属的计划。
         * @return 所持有的演化计划共享指针引用。
         */
        const std::shared_ptr<const ThermalEvolutionPlan>& plan() const noexcept { return plan_; }
        /*!
         * @brief 查询快照时刻。
         * @return 以秒为单位的分析时刻。
         */
        double time() const noexcept { return time_; }
        /*!
         * @brief 查询体源取样。
         * @return 按源定义下标排列的取值数组引用。
         */
        const std::vector<double>& sources() const noexcept { return sources_; }
        /*!
         * @brief 查询自然边界的主参数样本。
         * @return 按边界定义下标排列的热流或传热系数样本数组引用。
         */
        const std::vector<double>& primary() const noexcept { return primary_; }
        /*!
         * @brief 查询对流环境温度样本。
         * @return 按边界定义下标排列的环境温度数组引用。
         */
        const std::vector<double>& ambient() const noexcept { return ambient_; }
        /*!
         * @brief 查询约束在快照时刻的规定值。
         * @return 按受约束自由度顺序排列的开尔文温度数组引用。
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
     * @brief 求值指定时刻的热源和边界，并归并约束。
     *
     * @details
     * 检查时刻处于分析闭区间，按原定义索引求值体源、热流、对流和规定温度。随后沿约束来源段检查多个边界是否对同一自由度给出一致的温度，再写入约束数组。积分可按定义下标查取值，系统工厂按约束序使用温度。
     *
     * @par 数组含义
     *
     * 每种自然边界只读取适用的数组槽。热流使用 primary()，对流同时使用 primary() 和
     * ambient()，规定温度经过约束来源检查后从 constraints() 读取。后续快照保留同一索引布局，设备上下文据此比较变化。
     *
     * @param[in] plan 非空的演化计划。
     * @param[in] time 求值时刻，单位 s。
     * @return 对应计划与时刻的主机快照。
     * @throws std::invalid_argument 计划为空、时刻非法或标量定义无效。
     * @throws std::out_of_range 时间表拒绝所需时刻。
     * @throws std::domain_error 同一受约束自由度的温度值冲突。
     * @throws std::overflow_error 插值或相关参数乘积不可表示。
     */
    EvaluatedThermalState evaluateThermalState(std::shared_ptr<const ThermalEvolutionPlan> plan, double time);
    /**
     * @class emberfield::problem::ThermalNumericState
     * @brief 持有瞬态组装模型、确切参数快照和矩阵修订。
     *
     * @details
     * 模型和快照共享只读所有权，旧结果可与后续组装并存。矩阵修订在同一上下文内解释，载荷或规定温度改变时可以保持原修订。系统资源复用还需核对实际步长及来源。
     */
    class ThermalNumericState {
    public:
        /*!
         * @brief 查询已组装的同快照模型。
         * @return 模型的只读引用。
         * @throws std::logic_error 状态已经移出。
         */
        const AssembledThermalModel& model() const {
            if (!model_) {
                throw std::logic_error("数值状态已移动");
            }
            return *model_;
        }
        /*!
         * @brief 查询组装使用的确切快照。
         * @return 与 model() 共用的参数快照引用。
         * @throws std::logic_error 状态已经移出。
         */
        const EvaluatedThermalState& parameters() const {
            if (!parameters_) {
                throw std::logic_error("数值状态已移动");
            }
            return *parameters_;
        }
        /*!
         * @brief 查询空间矩阵在当前上下文中的修订。
         * @return 本次组装对应的修订号。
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
     * @brief 独占瞬态组装缓存并发布可独立保留的设备模型。
     *
     * @details
     * 在创建时所在的 CUDA
     * 设备准备公共散入映射、固定导热矩阵和容量矩阵。后续按参数变化分类更新体源、热流、对流载荷和空间矩阵。已发布模型保留旧资源，便于调用方同时引用前后时刻结果。
     *
     * 可移动的上下文随所有权转移固定设备及缓存。应在该设备上串行调用，观察者由调用方持有。组装快照可独立于时间游标，游标或会话负责推进已接受位置。
     *
     * @par 缓存的组成
     *
     * 固定体项和散入映射可跨全部步复用。动态缓存保存分开的体源、热流及对流环境温度载荷和上一次快照。即使只有约束值变化，返回结果仍绑定新快照，空间矩阵及总载荷可继续共享。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * bool spatialRevisionChanged(std::shared_ptr<const emberfield::problem::ThermalEvolutionPlan> plan,
     *                             double firstTime, double secondTime) {
     *     using namespace emberfield::problem;
     *     ThermalEvolutionContext context(plan);
     *     const auto first = context.assemble(evaluateThermalState(plan, firstTime));
     *     const auto second = context.assemble(evaluateThermalState(plan, secondTime));
     *     return second.matrixRevision() != first.matrixRevision();
     * }
     * @endcode
     */
    class ThermalEvolutionContext {
    public:
        /*!
         * @brief 创建无观察者的瞬态组装上下文。
         * @param[in] plan 非空演化计划。
         * @throws std::invalid_argument 计划为空。
         * @throws fem::EvaluationError 初始体积分失败。
         * @throws CudaError 设备查询或资源构造失败。
         */
        explicit ThermalEvolutionContext(std::shared_ptr<const ThermalEvolutionPlan> plan);
        /*!
         * @brief 在当前设备上建立固定体项及可复用的散入资源。
         *
         * @details
         * 求值起始快照，分批生成导热和容量矩阵并散入，两者共用设备符号映射。观察者接收初始体组装和后续刷新涉及的批进度。
         *
         * @param[in] plan 非空演化计划。
         * @param[in,out] observer 可空的借用进度观察者，须覆盖上下文使用期。
         * @throws std::invalid_argument 计划为空。
         * @throws fem::EvaluationError 初始体积分失败。
         * @throws CudaError 设备查询、分配或执行失败。
         */
        ThermalEvolutionContext(std::shared_ptr<const ThermalEvolutionPlan> plan, ProgressObserver* observer);
        ~ThermalEvolutionContext(); //!< RAII释放资源。
        ThermalEvolutionContext(ThermalEvolutionContext&&) noexcept; //!< 移动所有权。
        ThermalEvolutionContext& operator=(ThermalEvolutionContext&&) noexcept; //!< 移动所有权。
        ThermalEvolutionContext(const ThermalEvolutionContext&) = delete; //!< 不复制可变缓存。
        ThermalEvolutionContext& operator=(const ThermalEvolutionContext&) = delete; //!< 不复制可变缓存。
        /*!
         * @brief 使用同源快照更新受影响的组装分量。
         *
         * @details
         * 首次构建全部动态分量，随后精确比较体源、热流、对流系数和环境温度。体源或热流变化时分别更新各自载荷。对流系数变化时同时更新对流矩阵及载荷并递增空间矩阵修订。仅环境温度变化时更新对流载荷。约束值由新快照携带并在系统工厂应用。
         *
         * 若载荷有更新，汇合各分量并校验系统数值。成功后发布模型和参数快照，再更新缓存引用。已发布的模型继续保有原来的只读资源。
         *
         * @par 修订号与发布时间
         *
         * 第一次组装提交初始空间矩阵修订。新参数若只改变源、通量、环境温度或规定温度，可沿用当前修订。修订随新空间矩阵发布才更新。比较依据是本上下文最后一次成功组装的快照，可组装任意合法时刻，时间先后由上层游标单独约束。
         *
         * @param[in] state 同一演化计划求得的快照。
         * @pre 在上下文固定设备上串行调用。
         * @return 同时刻模型、参数快照和修订。
         * @throws std::invalid_argument 上下文已移出，或快照及设备错配。
         * @throws std::overflow_error 修订号或数值溢出。
         * @throws fem::EvaluationError 局部积分失败。
         * @throws CudaError 设备执行或结果检查失败。
         */
        ThermalNumericState assemble(const EvaluatedThermalState& state);

    private:
        struct Impl; //!< 内部资源与分类依赖。
        std::unique_ptr<Impl> impl_; //!< 独占缓存。
    };
    /*!
     * @brief 通过既有上下文组装该时刻的数值模型。
     *
     * @details
     * 来源检查、分量刷新和发布委托给 ThermalEvolutionContext::assemble()。
     *
     * @param[in,out] context 可写的组装上下文。
     * @param[in] state 同源时刻快照。
     * @return 对应快照的设备数值状态。
     * @see ThermalEvolutionContext::assemble
     */
    inline ThermalNumericState assembleThermalState(ThermalEvolutionContext& context,
                                                    const EvaluatedThermalState& state) {
        return context.assemble(state);
    }
    /**
     * @class emberfield::problem::ThermalTimeCursor
     * @brief 沿名义网格和时变事件提出瞬态候选区间。
     *
     * @details
     * 构造时模拟调度，计算切分后的步数。peek()
     * 从名义节点、下一事件及终点中选最早者作为步末。事件切分区间后保留原名义网格，只有 accept()
     * 更新已接受位置。每个游标持有共享计划和独立调度状态。
     *
     * @par 步号与事件
     *
     * 首候选编号为 1。若名义节点为 1.0 s 和 2.0 s，中间存在 1.5 s 事件，调度依次生成 1.0、1.5、2.0 s
     * 的步末。相同的名义时间与事件只产生一个候选终点。未接受时重复 peek() 会得到相同候选。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <functional>
     *
     * void visitAcceptedSteps(
     *     std::shared_ptr<const emberfield::problem::ThermalEvolutionPlan> plan,
     *     const std::function<bool(const emberfield::problem::TimeStep&)>& evaluateCandidate) {
     *     emberfield::problem::ThermalTimeCursor cursor(plan);
     *     while (const auto candidate = cursor.peek()) {
     *         if (!evaluateCandidate(*candidate)) {
     *             break;
     *         }
     *         cursor.accept(*candidate);
     *     }
     * }
     * @endcode
     */
    class ThermalTimeCursor {
    public:
        /*!
         * @brief 初始化起始调度状态并计数全部切分后的计划步。
         * @param[in] plan 含时间区间和事件的非空演化计划。
         * @throws std::invalid_argument 计划为空或调度输入非法。
         * @throws std::length_error 计划步数超过实际步预算。
         * @throws std::overflow_error 时间节点或跨度不可表示。
         */
        explicit ThermalTimeCursor(std::shared_ptr<const ThermalEvolutionPlan> plan);
        /*!
         * @brief 查询下一候选并保留当前位置。
         * @return 下一步编号与区间，到达终点时为空。
         * @throws std::length_error 剩余步数预算不足。
         * @throws std::overflow_error 候选无法形成有限正跨度。
         */
        std::optional<TimeStep> peek() const;
        /*!
         * @brief 提交与当前位置匹配的候选步。
         *
         * @details
         * 核对步号、起止及实际跨度，再更新名义网格索引、事件索引和接受计数。调用方在数值接受后提交。
         *
         * @param[in] step 当前候选步。
         * @throws std::invalid_argument 候选与当前位置不匹配。
         * @throws std::length_error 实际步数超限。
         * @throws std::overflow_error 调度状态不可表示。
         */
        void accept(const TimeStep& step);
        /*!
         * @brief 查询事件切分后的计划步数。
         * @return 从起点至终点的计划步数。
         */
        std::size_t plannedSteps() const noexcept { return planned_; }

    private:
        std::shared_ptr<const ThermalEvolutionPlan> plan_; //!< 事件所有权。
        ThermalScheduleState state_; //!< 借用算法推进的独立状态。
        std::size_t planned_{}; //!< 预检实际步数。
    };
    /*!
     * @brief 用前态与候选末态构造时变后向 Euler 系统。
     *
     * @details
     * 核对前后快照的计划身份、步端点与实际跨度，再以起点快照校验历史温度的约束槽。用候选终点的空间矩阵、容量和载荷建立系统，以候选末态规定温度消元。游标和前态由上层管理。
     *
     * @par 前后约束
     *
     * 前态温度向量按起点快照验证，右端中的历史项取完整空间温度。系统消元使用终点快照，因而受约束位置可以保持不变而温度随时间变化。容量项按实际步长缩放，事件切分后应直接使用候选的
     * duration_。
     *
     * @param[in] numeric 候选终点的组装状态。
     * @param[in] previous 前态的全空间设备温度，单位 K。
     * @param[in] previousState 同计划在步起点的快照。
     * @param[in] step 有限正跨度的候选区间，单位 s。
     * @return 施加末态约束的候选线性系统。
     * @throws std::invalid_argument 模型来源、时间、历史向量或步长不相容。
     * @throws std::overflow_error 离散或消元结果不可表示。
     * @throws CudaError 设备操作失败。
     */
    systems::LinearSystem buildThermalStepSystem(const ThermalNumericState& numeric, const Vector<double>& previous,
                                                 const EvaluatedThermalState& previousState, const TimeStep& step);
} // namespace emberfield::problem
