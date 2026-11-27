/**
 * @file include/Backend/Case/Session.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 内存热算例准备与有事务边界的运行会话。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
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
     * @code
     * auto stage=result.diagnostics_[0].stage_;
     * @endcode
     */
    struct CaseStageDiagnostics {
        std::string stage_; //!< binding、space或preparation。
        Diagnostics diagnostics_; //!< 对应阶段的有界诊断。
    };
    /**
     * @struct emberfield::problem::CasePreparation
     * @brief 只有完整准备成功才返回prepared。
     * @code
     * if(result.prepared_) use(result.prepared_);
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
     * const auto preparation = prepareCase(definition, mesh);
     * if (preparation.prepared_) {
     *     CaseSession session(preparation.prepared_);
     *     session.assemble();
     * }
     * @endcode
     */
    CasePreparation prepareCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                const CaseComputeLimits& limits = {});
    /**
     * @class emberfield::problem::CaseScheduleError
     * @brief 时间调度预检失败，FrontEnd可将其映射为输入错误。
     * @code
     * catch(const CaseScheduleError& error) { report(error.what()); }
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
         * @brief 准备后处理和求解资源。
         * @param[in] prepared 完整上下文。
         * @param[in] options 组装选项。
         * @param[in,out] progress 可空借用组装观察者。
         * @param[in,out] iteration 可空借用迭代观察者。
         * @pre 观察者和上下文覆盖调用，串行使用。
         * @note 无，准备错误传播。
         * @code
         * CaseSession session(prepared,options,&progress,&iteration);
         * @endcode
         */
        explicit CaseSession(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {},
                             ProgressObserver* progress = nullptr, IterationObserver<double>* iteration = nullptr);
        ~CaseSession() noexcept; //!< 释放执行状态，无参数、额外前提或返回值。
        CaseSession(const CaseSession&) = delete; //!< 独占运行状态。
        CaseSession& operator=(const CaseSession&) = delete; //!< 禁止覆盖运行。
        /*!
         * @brief 建立初始模型及时间计划，无参数。
         * @pre 尚未组装。
         * @note 无，调度失败CaseScheduleError。
         * @code
         * session.assemble();
         * @endcode
         */
        void assemble();
        /*!
         * @brief 为下一步评估参数、组装系统，无参数。
         * @pre 已组装且无未提交候选。
         * @return 是否存在候选；失败不推进历史。
         * @code
         * while(session.beginStep()) {}
         * @endcode
         */
        bool beginStep();
        /*!
         * @brief 准备候选求解，无参数。
         * @pre 候选存在且buildSystem成功，尚未setup。
         * @note 无。
         * @code
         * session.setupSolve();
         * @endcode
         */
        void setupSolve();
        /*!
         * @brief 建立当前候选系统，无参数。
         * @pre beginStep成功且尚未构建系统。
         * @note 无。
         * @code
         * session.buildSystem();
         * @endcode
         */
        void buildSystem();
        /*!
         * @brief 无副作用查看下一时间段，无参数。
         * @pre 已组装且为瞬态。
         * @return 下一步或终点空值。
         * @code
         * auto step=session.nextStep();
         * @endcode
         */
        std::optional<TimeStep> nextStep() const;
        /*!
         * @brief 求解当前候选，无参数。
         * @pre setupSolve成功。
         * @return 求解报告。
         * @code
         * auto report=session.solve();
         * @endcode
         */
        SolveResult<double> solve();
        /*!
         * @brief 规定温度投影及真实残差复核，无参数。
         * @pre solve已收敛。
         * @return 残差与阈值。
         * @code
         * auto [r,tol]=session.check();
         * @endcode
         */
        std::pair<double, double> check();
        /*!
         * @brief 评估候选或初态的场、能量和监测。
         * @param[in] includeFrame 是否构造完整场。
         * @param[in] initial 是否瞬态初态。
         * @pre initial时尚未beginStep，否则候选已通过check。
         * @return 独立结果；异常不提交历史。
         * @code
         * auto f=session.fields(true);
         * @endcode
         */
        ThermalFields fields(bool includeFrame, bool initial = false);
        /*!
         * @brief 消费者成功后提交历史，无参数。
         * @pre 当前候选已复核且fields成功，消费者成功。
         * @note 无；设备复制失败仍不推进时间。
         * @code
         * session.commitStep();
         * @endcode
         */
        void commitStep();
        /*!
         * @brief 查询计划步数，无参数。
         * @pre 已组装。
         * @return 稳态1或预检的实际步数。
         * @code
         * auto n=session.plannedSteps();
         * @endcode
         */
        std::size_t plannedSteps() const noexcept;
        /*!
         * @brief 查询内部时间表节点数，无参数。
         * @pre 已组装。
         * @return 瞬态内部事件数，稳态0。
         * @code
         * auto n=session.eventCount();
         * @endcode
         */
        std::size_t eventCount() const noexcept;
        /*!
         * @brief 当前候选时间段，无参数。
         * @pre 已组装。
         * @return 稳态空值或借用候选。
         * @code
         * auto step=session.step();
         * @endcode
         */
        const std::optional<TimeStep>& step() const noexcept;
        /*!
         * @brief 查询同源模型，无参数。
         * @pre 已组装。
         * @return 只读借用。
         * @code
         * auto& model=session.model();
         * @endcode
         */
        const AssembledThermalModel& model() const noexcept;
        /*!
         * @brief 借用后处理计划，无参数。
         * @pre 会话存活。
         * @return 只读计划。
         * @code
         * auto& plan=session.postprocess();
         * @endcode
         */
        const ThermalPostprocessPlan& postprocess() const noexcept;

    private:
        struct Impl; //!< 模型、计划、历史与候选状态。
        std::unique_ptr<Impl> impl_; //!< 拥有会话全部可变资源。
    };
} // namespace emberfield::problem
