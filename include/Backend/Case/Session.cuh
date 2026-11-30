/**
 * @file include/Backend/Case/Session.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供内存算例的分阶段运行会话。
 *
 * @details
 * 会话依次接受校验、准备、组装、系统构建、求解及结果生成请求，握有各阶段共享资源。稳态通过单系统入口运行，瞬态先取得候选步，再在结果被接受后提交历史和游标。
 *
 * 构建和进度以阶段报告及观察者与调用方交换。Frontend 按自己的文件和交互策略消费内存结果。
 */
#pragma once
#include <Backend/Case/ComputeLimits.cuh>
#include <Backend/Case/Postprocess.cuh>
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Case/Temporal.cuh>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::CaseStageDiagnostics
     * @brief 阶段诊断，不带文件对象。
     * @code{.cpp}
     * auto stage = result.diagnostics_[0].stage_;
     * @endcode
     */
    struct CaseStageDiagnostics {
        std::string stage_; //!< binding、space或preparation。
        Diagnostics diagnostics_; //!< 对应阶段的有界诊断。
    };
    /**
     * @struct emberfield::problem::CasePreparation
     * @brief 只有完整准备成功才返回prepared。
     * @code{.cpp}
     * // definition 是内存算例，mesh 是与它对应的只读网格。
     * const auto preparation = prepareCase(definition, mesh);
     * if (!preparation.prepared_) {
     *     for (const auto& stage : preparation.diagnostics_) {
     *         // 按阶段记录 stage.stage_ 与 stage.diagnostics_.entries()。
     *     }
     *     return;
     * }
     *
     * CaseSession session(preparation.prepared_);
     * session.assemble();
     * @endcode
     */
    struct CasePreparation {
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 成功准备上下文或空。
        std::vector<CaseStageDiagnostics> diagnostics_; //!< 已运行阶段的诊断，保留阶段顺序。
    };
    /*!
     * @brief 绑定并准备内存算例，不加载文件。
     *
     * @details 首先校验物理定义与共享网格的活动域及边界关系，然后为活动域建立
     * 温度自由度和局部映射。最后准备几何、积分及热条件。每个阶段只在所需前一
     * 阶段成功后运行，诊断按运行顺序保存。
     *
     * 得到非空的准备对象后可创建 CaseSession。算例准备建立的是离散输入，
     * 全局数值模型和时间候选在运行会话中创建。
     *
     * @param[in] definition 物理定义。
     * @param[in] mesh 共享不可变网格。
     * @param[in] limits 计算预算。
     * @pre 网格不经其他别名修改，当前CUDA设备有效。
     * @return 成功时包含完整准备对象。失败时准备对象为空，并携带已执行阶段的诊断。
     * @note 资源异常向调用方传播。
     * @code{.cpp}
     * // 网格和定义已由调用方加载，limits 为本次准备的资源预算。
     * const auto result = prepareCase(definition, mesh, limits);
     * if (!result.prepared_) {
     *     for (const auto& stage : result.diagnostics_) {
     *         // 将阶段名和各诊断条目交给界面。
     *     }
     *     return;
     * }
     *
     * CaseSession session(result.prepared_);
     * session.assemble();
     * // 组装成功后可以开始第一段候选求解。
     * @endcode
     */
    CasePreparation prepareCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                const CaseComputeLimits& limits = {});
    /**
     * @class emberfield::problem::CaseScheduleError
     * @brief 时间调度预检失败，FrontEnd可将其映射为输入错误。
     * @code{.cpp}
     * // session 已由瞬态准备对象创建。
     * try {
     *     session.assemble();
     * }
     * catch (const CaseScheduleError& error) {
     *     const std::string message = error.what();
     *     // 将调度预检错误交给调用者，结束该次运行。
     *     return;
     * }
     * @endcode
     */
    class CaseScheduleError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };
    /**
     * @class emberfield::problem::CaseSession
     * @brief 在内存中编排热算例的组装、求解及候选步提交。
     *
     * @details 会话保留准备好的算例、全局热模型、线性求解会话和后处理计划。Frontend
     * 通过这个接口组织文件发布，库调用方也可以把结果交给自己的消费者。
     *
     * @par 执行顺序
     * assemble 建立全局模型并预检时间调度。每个候选步依次执行 beginStep、buildSystem、setupSolve 和
     * solve。瞬态使用上次提交的温度和当前实际步长。稳态只有一个候选。
     *
     * @par 接受条件
     * solve 收敛后调用 check，对解投影规定温度并重新计算接受残差。复核达标后调用
     * fields，以计算热量诊断、监测和可选的完整场。调用方成功消费结果后再执行
     * commitStep。提交是更新历史温度和时刻的边界。
     *
     * @par 借用与失败
     * 会话通过共享指针持有算例。可选观察者须在会话使用期间有效，各方法须串行调用。组装异常、数值失败或消费者失败时可以销毁会话，未提交的候选没有推进历史。
     *
     * @par 使用示例
     * @code{.cpp}
     * // prepared 是 prepareCase 返回的非空准备结果。
     * emberfield::problem::CaseSession session(prepared);
     * session.assemble();
     * while (session.beginStep()) {
     *     session.buildSystem();
     *     session.setupSolve();
     *     const auto report = session.solve();
     *     if (report.status_ != emberfield::SolveStatus::Converged) {
     *         break;
     *     }
     *     const auto [residual, tolerance] = session.check();
     *     if (!std::isfinite(residual) || residual > tolerance) {
     *         break;
     *     }
     *     auto fields = session.fields(false);
     *     // 消费 fields 成功后提交。
     *     session.commitStep();
     * }
     * @endcode
     */
    class CaseSession {
    public:
        /*!
         * @brief 根据已准备的热算例创建独占执行会话。
         *
         * @details
         * 准备对象决定网格、自由度顺序、材料和时间定义。构造过程建立共享该输入的后处理定位，并依据算例中的线性求解选项创建求解会话。系统组装及初态建立留给
         * assemble，使调用者可以分别计时和呈现进度。
         *
         * 两个观察器均为可选借用。组装进度描述当前批次的工作，迭代观察器由线性求解入口在求解期间调用。观察器与会话的运行须由调用者串行安排。
         * @param[in] prepared 非空的算例准备结果。
         * @param[in] options 组装计划使用的批处理和设备限制。
         * @param[in] progress 组装进度观察器，空指针表示不报告。
         * @param[in] iteration 线性求解迭代观察器，空指针表示不报告。
         * @pre 观察器若非空，必须在会话使用期间有效。
         * @throws std::invalid_argument 准备对象为空，或下层拒绝无效输入。
         *
         * @code{.cpp}
         * CaseSession session(prepared, options, progress, iteration);
         * session.assemble();
         * @endcode
         */
        explicit CaseSession(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {},
                             ProgressObserver* progress = nullptr, IterationObserver<double>* iteration = nullptr);
        ~CaseSession() noexcept; //!< 释放执行状态，无参数、额外前提或返回值。
        CaseSession(const CaseSession&) = delete; //!< 独占运行状态。
        CaseSession& operator=(const CaseSession&) = delete; //!< 禁止覆盖运行。
        /*!
         * @brief 为会话构造共享的组装计划和热模型。
         *
         * @details
         * 从成功准备的内存算例建立符号计划。稳态路径得到未消元模型；瞬态路径使用相应的演化计划和执行上下文组织固定矩阵及后续时间样本。
         *
         * 会话持有准备和组装资源，调用方通过公开阶段入口继续系统构建和求解。任何失败按会话阶段状态传播，不产生可继续提交的部分结果。
         * @pre 尚未组装。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * session.assemble();
         * @endcode
         */
        void assemble();
        /*!
         * @brief 打开下一段候选热求解。
         *
         * @details
         * 稳态允许提交一次求解。瞬态先从游标查看下一段，并以该段的终点时间求值材料源项与边界条件，再将变化应用于数值装配上下文。系统、
         * 求解与后处理标志在进入新候选时重新建立。
         *
         * 这一步保留已接受的温度和参数作为历史。后续需要按 buildSystem、setupSolve、solve、check、fields
         * 的顺序取得并检验候选，最终通过 commitStep 推进历史。
         * @pre 会话已成功 assemble，且上一候选已经完成提交。
         * @return 已打开候选时返回真，稳态已提交或瞬态时间表已耗尽时返回假。
         * @throws std::logic_error 尚未装配或仍有待提交候选。
         *
         * @code{.cpp}
         * if (session.beginStep()) {
         *     session.buildSystem();
         * }
         * @endcode
         */
        bool beginStep();
        /*!
         * @brief 为当前候选系统准备求解器、初猜与残差复核资源。
         *
         * @details
         * 将当前离散系统和矩阵修订号交给线性求解会话。瞬态额外传入实际步长和已接受的温度。求解器据此决定是否复用矩阵相关资源，并按配置从历史温度复制初猜或清零。
         *
         * 初始化成功后才开放 solve。候选系统、右端和历史温度仍由当前热会话持有。检查和后处理将读取同一候选的求解结果。
         * @pre 已开始候选步并成功建立系统，本步尚未准备求解器。
         * @note 本函数无返回值。
         * @throws std::logic_error 候选状态或调用顺序不合法。
         *
         * @code{.cpp}
         * session.buildSystem();
         * session.setupSolve();
         * @endcode
         */
        void setupSolve();
        /*!
         * @brief 为稳态会话建立待求解线性系统。
         *
         * @details
         * 以组装后的热模型检查连通分量和规定温度，再构造并保存已消元的全局矩阵与右端。此阶段只准备输入给后续求解，不向调用方承诺已收敛解。
         *
         * 如果是瞬态，系统跟随 beginStep 产生，历史必须在候选被接受后经 commitStep 更新。
         * @pre beginStep成功且尚未构建系统。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * session.buildSystem();
         * @endcode
         */
        void buildSystem();
        /*!
         * @brief 无副作用查看下一时间段，无参数。
         * @pre 已组装且为瞬态。
         * @return 下一步或终点空值。
         * @code{.cpp}
         * auto step = session.nextStep();
         * @endcode
         */
        std::optional<TimeStep> nextStep() const;
        /*!
         * @brief 执行当前待求解系统并返回终止报告。
         *
         * @details
         * 调用已准备的线性求解组件并保存该次近似温度及终止报告。初值、维度和设备与当前候选系统匹配；观察者可以同步接收标量进度。
         *
         * 调用方根据报告决定是否进入后处理。对瞬态，成功计算候选温度与推进已接受历史是不同阶段，只有 commitStep
         * 推进本步。
         * @pre setupSolve成功。
         * @return 求解报告。
         *
         * @code{.cpp}
         * // 本步已经 beginStep 并 buildSystem。
         * session.setupSolve();
         * const auto report = session.solve();
         * if (report.status_ != emberfield::SolveStatus::Converged) {
         *     // 记录 report.residualNorm_，本候选未达到求解条件。
         *     return;
         * }
         *
         * const auto [residual, tolerance] = session.check();
         * if (std::isfinite(residual) && residual <= tolerance) {
         *     const auto fields = session.fields(false);
         *     // 成功消费 fields 后才推进已接受的状态。
         *     session.commitStep();
         * }
         * @endcode
         */
        SolveResult<double> solve();
        /*!
         * @brief 规定温度投影及真实残差复核，无参数。
         *
         * @details
         * 将线性求解器报告收敛的候选温度投影至规定温度集合。稳态采用准备好的固定约束，时变步采用本步末时刻的约束。随后在投影后的候选上重新计算真实残差及与本次右端相匹配的验收阈值。
         *
         * 只有有限残差不超过阈值时，才开放候选的后处理。调用者可检查这对数值，为失败的候选给出诊断，或在满足阈值时继续生成结果。
         *
         * @throws std::logic_error 没有正在处理且已收敛的候选。
         *
         * @pre solve已收敛。
         * @return 残差与阈值。
         * @code{.cpp}
         * auto [r, tol] = session.check();
         * @endcode
         */
        std::pair<double, double> check();
        /*!
         * @brief 从候选温度或瞬态初值生成场、监测和热平衡结果。
         *
         * @details
         * 普通候选使用 check
         * 已投影并验收的温度。瞬态额外带入前一步温度、旧时刻的参数和实际步长，以便在同一自由度布局上评估储热项。
         * includeFrame 仅控制可视化场快照，热量平衡和监测仍按配置求值。
         *
         * 初态入口用于装配后且第一次推进前，以步号零和初始温度生成独立结果。普通候选成功后会标记后处理完成，供调用者在消费结果之后提交。
         * @param[in] includeFrame 是否生成可视化场快照。
         * @param[in] initial 是否读取尚未推进的瞬态初始状态。
         * @pre 普通候选已通过真实残差复核，或处于已装配且尚未开始候选的瞬态初始状态。
         * @return 包含热平衡、监测及可选场快照的本次结果。
         * @throws std::logic_error 会话当前不能读取请求的状态。
         *
         * @code{.cpp}
         * const auto [residual, tolerance] = session.check();
         * if (std::isfinite(residual) && residual <= tolerance) {
         *     const auto fields = session.fields(true);
         *     session.commitStep();
         * }
         * @endcode
         */
        ThermalFields fields(bool includeFrame, bool initial = false);
        /*!
         * @brief 提交已完成的瞬态步及相应历史。
         *
         * @details
         * 只有当前候选满足会话要求时才接受时间游标并将其温度作为下一步历史。会话将本步的候选状态和此前的已接受状态分开保存，
         * 以允许在消费者失败时终止或按相应路径重试。
         *
         * Frontend 应在确认本步结果已被所需消费者接受后再调用。重复提交以及阶段不匹配按会话契约拒绝。
         * @pre 当前候选已复核且fields成功，消费者成功。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * session.commitStep();
         * @endcode
         */
        void commitStep();
        /*!
         * @brief 查询计划步数，无参数。
         * @pre 已组装。
         * @return 稳态1或预检的实际步数。
         * @code{.cpp}
         * auto n = session.plannedSteps();
         * @endcode
         */
        std::size_t plannedSteps() const noexcept;
        /*!
         * @brief 查询内部时间表节点数，无参数。
         * @pre 已组装。
         * @return 瞬态内部事件数，稳态0。
         * @code{.cpp}
         * auto n = session.eventCount();
         * @endcode
         */
        std::size_t eventCount() const noexcept;
        /*!
         * @brief 当前候选时间段，无参数。
         * @pre 已组装。
         * @return 稳态空值或借用候选。
         * @code{.cpp}
         * auto step = session.step();
         * @endcode
         */
        const std::optional<TimeStep>& step() const noexcept;
        /*!
         * @brief 查询同源模型，无参数。
         * @pre 已组装。
         * @return 只读借用。
         * @code{.cpp}
         * auto& model = session.model();
         * @endcode
         */
        const AssembledThermalModel& model() const noexcept;
        /*!
         * @brief 借用后处理计划，无参数。
         * @pre 会话存活。
         * @return 只读计划。
         * @code{.cpp}
         * auto& plan = session.postprocess();
         * @endcode
         */
        const ThermalPostprocessPlan& postprocess() const noexcept;

    private:
        struct Impl; //!< 模型、计划、历史与候选状态。
        std::unique_ptr<Impl> impl_; //!< 拥有会话全部可变资源。
    };
} // namespace emberfield::problem
