/** @file Session.cuh @brief 内存热算例准备与有事务边界的运行会话。 */
#pragma once
#include <Backend/Case/ComputeLimits.cuh>
#include <Backend/Case/Postprocess.cuh>
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Case/Temporal.cuh>
namespace emberfield::problem {
    /** @brief 阶段诊断，不带文件对象。@code auto stage=result.diagnostics_[0].stage_; @endcode */
    struct CaseStageDiagnostics {
        std::string stage_; ///< binding、space或preparation。
        Diagnostics diagnostics_; ///< 对应阶段的有界诊断。
    };
    /** @brief 只有完整准备成功才返回prepared。@code if(result.prepared_) use(result.prepared_); @endcode */
    struct CasePreparation {
        std::shared_ptr<const PreparedThermalCase> prepared_; ///< 成功准备上下文或空。
        std::vector<CaseStageDiagnostics> diagnostics_; ///< 已运行阶段的诊断，保留阶段顺序。
    };
    /** @brief 绑定并准备内存算例，不加载文件。
     * @param definition 物理定义。@param mesh 共享不可变网格。@param limits 计算预算。
     * @pre 网格不经其他别名修改，当前CUDA设备有效。@return 完整上下文或诊断，资源异常传播。
     * @code auto p=prepareCase(definition,mesh); @endcode */
    CasePreparation prepareCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                const CaseComputeLimits& limits = {});
    /** @brief 时间调度预检失败，FrontEnd可将其映射为输入错误。
     * @code catch(const CaseScheduleError& error) { report(error.what()); } @endcode */
    class CaseScheduleError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };
    /** @brief 拥有模型、时间推进状态、求解与后处理资源，不访问文件、终端或信号。
     * @details beginStep只建立候选，commitStep才替换历史温度和时刻。消费者必须在后处理和发布成功后提交。
     * 同实例不可并发；失败可销毁，未提交步不推进历史。
     * @code CaseSession session(prepared); session.assemble(); while(session.beginStep()) { session.buildSystem();
     * session.setupSolve(); session.solve(); session.check(); session.fields(false); session.commitStep(); } @endcode
     */
    class CaseSession {
    public:
        /** @brief 准备后处理和求解资源。@param prepared 完整上下文。@param options 组装选项。
         * @param progress 可空借用组装观察者。@param iteration 可空借用迭代观察者。
         * @pre 观察者和上下文覆盖调用，串行使用。@note 无，准备错误传播。
         * @code CaseSession session(prepared,options,&progress,&iteration); @endcode */
        explicit CaseSession(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {},
                             ProgressObserver* progress = nullptr, IterationObserver<double>* iteration = nullptr);
        ~CaseSession() noexcept; ///< 释放执行状态，无参数、额外前提或返回值。
        CaseSession(const CaseSession&) = delete; ///< 独占运行状态。
        CaseSession& operator=(const CaseSession&) = delete; ///< 禁止覆盖运行。
        /** @brief 建立初始模型及时间计划，无参数。@pre 尚未组装。@note 无，调度失败CaseScheduleError。
         * @code session.assemble(); @endcode */
        void assemble();
        /** @brief 为下一步评估参数、组装系统，无参数。@pre 已组装且无未提交候选。
         * @return 是否存在候选；失败不推进历史。@code while(session.beginStep()) {} @endcode */
        bool beginStep();
        /** @brief 准备候选求解，无参数。@pre 候选存在且buildSystem成功，尚未setup。@note 无。
         * @code session.setupSolve(); @endcode */
        void setupSolve();
        /** @brief 建立当前候选系统，无参数。@pre beginStep成功且尚未构建系统。@note 无。
         * @code session.buildSystem(); @endcode */
        void buildSystem();
        /** @brief 无副作用查看下一时间段，无参数。@pre 已组装且为瞬态。
         * @return 下一步或终点空值。@code auto step=session.nextStep(); @endcode */
        std::optional<TimeStep> nextStep() const;
        /** @brief 求解当前候选，无参数。@pre setupSolve成功。@return 求解报告。
         * @code auto report=session.solve(); @endcode */
        SolveResult<double> solve();
        /** @brief 规定温度投影及真实残差复核，无参数。@pre solve已收敛。
         * @return 残差与阈值。@code auto [r,tol]=session.check(); @endcode */
        std::pair<double, double> check();
        /** @brief 评估候选或初态的场、能量和监测。@param includeFrame 是否构造完整场。
         * @param initial 是否瞬态初态。@pre initial时尚未beginStep，否则候选已通过check。
         * @return 独立结果；异常不提交历史。@code auto f=session.fields(true); @endcode */
        ThermalFields fields(bool includeFrame, bool initial = false);
        /** @brief 消费者成功后提交历史，无参数。@pre 当前候选已复核且fields成功，消费者成功。
         * @note 无；设备复制失败仍不推进时间。@code session.commitStep(); @endcode */
        void commitStep();
        /** @brief 查询计划步数，无参数。@pre 已组装。@return 稳态1或预检的实际步数。
         * @code auto n=session.plannedSteps(); @endcode */
        std::size_t plannedSteps() const noexcept;
        /** @brief 查询内部时间表节点数，无参数。@pre 已组装。@return 瞬态内部事件数，稳态0。
         * @code auto n=session.eventCount(); @endcode */
        std::size_t eventCount() const noexcept;
        /** @brief 当前候选时间段，无参数。@pre 已组装。@return 稳态空值或借用候选。
         * @code auto step=session.step(); @endcode */
        const std::optional<TimeStep>& step() const noexcept;
        /** @brief 查询同源模型，无参数。@pre 已组装。@return 只读借用。
         * @code auto& model=session.model(); @endcode */
        const AssembledThermalModel& model() const noexcept;
        /** @brief 借用后处理计划，无参数。@pre 会话存活。@return 只读计划。
         * @code auto& plan=session.postprocess(); @endcode */
        const ThermalPostprocessPlan& postprocess() const noexcept;

    private:
        struct Impl; ///< 模型、计划、历史与候选状态。
        std::unique_ptr<Impl> impl_; ///< 拥有会话全部可变资源。
    };
} // namespace emberfield::problem
