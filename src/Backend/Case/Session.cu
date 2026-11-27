/**
 * @file src/Backend/Case/Session.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 内存算例运行资源与接受后提交状态机。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/Session.cuh>
#include <Backend/Case/System.cuh>
#include <Backend/Case/TemperatureSpace.cuh>
#include <algorithm>
#include <cmath>
#include "StepSystemCache.cuh"
namespace emberfield::problem {
    CasePreparation prepareCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                const CaseComputeLimits& limits) {
        CasePreparation result;
        auto bound = bindCase(definition, std::move(mesh), limits.case_);
        result.diagnostics_.push_back({"binding", std::move(bound.diagnostics_)});
        if (!bound.bound_) {
            return result;
        }
        auto space = buildTemperatureSpace(*bound.bound_, limits.space_);
        result.diagnostics_.push_back({"space", std::move(space.diagnostics_)});
        if (!space.space_) {
            return result;
        }
        auto prepared = prepareThermalCase(bound.bound_, space.space_, limits.preparation_);
        result.diagnostics_.push_back({"preparation", prepared.diagnostics()});
        if (prepared.ok()) {
            result.prepared_ = prepared.prepared();
        }
        return result;
    }
    /**
     * @struct CaseSession::Impl
     * @brief 持有热模型、时间游标、已提交状态和未提交的候选资源。
     */
    struct CaseSession::Impl {
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 全部输入共享身份。
        ThermalAssemblyOptions options_; //!< 批与符号预算。
        ProgressObserver* progress_; //!< 借用计数观察者。
        ThermalPostprocessPlan postprocess_; //!< 拥有定位及设备批工作区。
        SolveSession solve_; //!< 拥有求解及接受复核计划。
        std::shared_ptr<const ThermalEvolutionPlan> evolutionPlan_; //!< 时间事件和不可变系数。
        std::optional<ThermalEvolutionContext> evolution_; //!< 可复用数值组装缓存。
        std::optional<ThermalTimeCursor> cursor_; //!< 只有提交才推进的时间游标。
        std::optional<EvaluatedThermalState> oldState_, //!< 最近提交时刻的温度相关物理参数。
            parameters_; //!< 当前候选时刻求值所得参数。
        std::optional<ThermalNumericState> numeric_; //!< 当前矩阵修订与载荷。
        std::optional<AssembledThermalModel> model_; //!< 初态或候选热模型。
        detail::ThermalStepSystemCache stepSystems_; //!< 最近精确dt的后向Euler系统计划。
        std::optional<systems::LinearSystem> system_; //!< 当前候选系统。
        std::optional<TimeStep> step_; //!< 当前未提交时间段。
        Vector<double> previous_; //!< 已提交历史温度。
        bool committed_{}; //!< 稳态是否已提交。
        bool pending_{}; //!< 是否存在未提交候选。
        bool systemBuilt_{}, //!< 候选系统是否已构建。
            solvePrepared_{}, //!< 当前候选求解是否已准备。
            solved_{}, //!< 是否已执行候选求解。
            postprocessed_{}; //!< 是否已完成候选后处理。
        bool checked_{}; //!< 候选是否已通过真实残差检查。
        /*!
         * @brief 持有准备上下文并初始化后处理与线性求解会话。
         * @param[in] prepared 已验证的非空准备上下文，移入内部共享指针。
         * @param[in] options 本次会话使用的组装预算和选项。
         * @param[in,out] progress 可空的借用组装观察者。
         * @param[in,out] iteration 可空的借用迭代观察者。
         * @pre 观察者覆盖会话中的全部调用，当前设备可用。
         * @note 无返回值，初始化失败通过异常报告。
         */
        Impl(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options,
             ProgressObserver* progress, IterationObserver<double>* iteration) :
            prepared_(std::move(prepared)), options_(options), progress_(progress), postprocess_(prepared_),
            solve_(prepared_->bound()->data().definition_.linearSolver_, iteration) {}
        /*!
         * @brief 读取与准备上下文绑定的算例定义。
         * @return 只读引用，其有效期受绑定对象的生命周期限制。
         * @note 无参数。
         */
        const CaseDefinition& definition() const { return prepared_->bound()->data().definition_; }
    };
    CaseSession::CaseSession(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options,
                             ProgressObserver* progress, IterationObserver<double>* iteration) {
        if (!prepared) {
            throw std::invalid_argument("CaseSession requires prepared input");
        }
        impl_ = std::make_unique<Impl>(std::move(prepared), options, progress, iteration);
    }
    CaseSession::~CaseSession() noexcept = default;
    void CaseSession::assemble() {
        auto& s = *impl_;
        if (s.model_) {
            throw std::logic_error("CaseSession is already assembled");
        }
        if (!s.definition().time_) {
            s.model_ = assembleThermalModel(buildThermalAssemblyPlan(s.prepared_, s.options_), s.progress_);
            return;
        }
        s.evolutionPlan_ = buildThermalEvolutionPlan(s.prepared_, s.options_);
        try {
            s.cursor_.emplace(s.evolutionPlan_);
        }
        catch (const std::exception& error) {
            throw CaseScheduleError(error.what());
        }
        s.oldState_ = evaluateThermalState(s.evolutionPlan_, s.definition().time_->start_);
        s.evolution_.emplace(s.evolutionPlan_, s.progress_);
        s.numeric_ = assembleThermalState(*s.evolution_, *s.oldState_);
        s.model_ = s.numeric_->model();
        s.previous_ = Vector<double>(std::span<const double>(*s.prepared_->conditions()->initialTemperature()));
    }
    bool CaseSession::beginStep() {
        auto& s = *impl_;
        if (!s.model_ || s.pending_) {
            throw std::logic_error("CaseSession cannot begin a step in this state");
        }
        if (!s.cursor_) {
            if (s.committed_) {
                return false;
            }
        }
        else {
            s.step_ = s.cursor_->peek();
            if (!s.step_) {
                return false;
            }
            s.parameters_ = evaluateThermalState(s.evolutionPlan_, s.step_->end_);
            s.numeric_ = assembleThermalState(*s.evolution_, *s.parameters_);
            s.model_ = s.numeric_->model();
        }
        s.system_.reset();
        s.systemBuilt_ = s.solvePrepared_ = s.solved_ = s.postprocessed_ = false;
        s.pending_ = true;
        s.checked_ = false;
        return true;
    }
    std::optional<TimeStep> CaseSession::nextStep() const {
        if (!impl_->cursor_) {
            throw std::logic_error("Transient schedule is unavailable");
        }
        return impl_->cursor_->peek();
    }
    void CaseSession::buildSystem() {
        auto& s = *impl_;
        if (!s.pending_ || s.systemBuilt_) {
            throw std::logic_error("Candidate system is unavailable or already built");
        }
        if (s.cursor_) {
            s.system_ = s.stepSystems_.build(*s.numeric_, s.previous_, *s.oldState_, *s.step_);
        }
        else {
            s.system_ = buildThermalSteadySystem(*s.model_);
        }
        s.systemBuilt_ = true;
    }
    void CaseSession::setupSolve() {
        auto& s = *impl_;
        if (!s.pending_ || !s.systemBuilt_ || s.solvePrepared_) {
            throw std::logic_error("Candidate system must be built before setup");
        }
        s.solve_.prepare(*s.system_, s.numeric_ ? s.numeric_->matrixRevision() : 0,
                         s.step_ ? std::optional<double>(s.step_->duration_) : std::nullopt,
                         s.cursor_ ? &s.previous_ : nullptr);
        s.solvePrepared_ = true;
    }
    SolveResult<double> CaseSession::solve() {
        auto& s = *impl_;
        if (!s.pending_ || !s.solvePrepared_ || s.solved_) {
            throw std::logic_error("Candidate solver must be prepared before solve");
        }
        auto result = s.solve_.solve(s.system_->rhs());
        s.solved_ = result.status_ == SolveStatus::Converged;
        return result;
    }
    std::pair<double, double> CaseSession::check() {
        auto& s = *impl_;
        if (!s.pending_ || !s.solved_) {
            throw std::logic_error("Candidate must converge before check");
        }
        const auto& constraints = s.prepared_->conditions()->constraints();
        const auto residual =
            s.solve_.projectAndCheck(s.system_->rhs(), constraints.dofs(),
                                     s.numeric_ ? s.numeric_->parameters().constraints() : constraints.temperatures());
        const auto tolerance = s.solve_.tolerance(s.system_->rhs());
        s.checked_ = std::isfinite(residual) && residual <= tolerance;
        return {residual, tolerance};
    }
    ThermalFields CaseSession::fields(bool includeFrame, bool initial) {
        auto& s = *impl_;
        if (initial) {
            if (!s.cursor_ || s.pending_ || s.committed_) {
                throw std::logic_error("Not an initial state");
            }
            return s.postprocess_.evaluate(*s.numeric_, s.previous_, nullptr, nullptr, {}, 0, true, includeFrame);
        }
        if (!s.pending_ || !s.checked_) {
            throw std::logic_error("Candidate is not accepted");
        }
        auto result = s.numeric_
            ? s.postprocess_.evaluate(*s.numeric_, s.solve_.candidate(), &s.previous_, &*s.oldState_,
                                      s.step_->duration_, s.step_->index_, false, includeFrame)
            : s.postprocess_.evaluate(*s.model_, s.solve_.candidate(), nullptr, {}, 0, {}, false, includeFrame);
        s.postprocessed_ = true;
        return result;
    }
    void CaseSession::commitStep() {
        auto& s = *impl_;
        if (!s.pending_ || !s.checked_ || !s.postprocessed_) {
            throw std::logic_error("Candidate must pass check and postprocess before commit");
        }
        if (s.cursor_) {
            auto previous = s.solve_.candidate();
            s.cursor_->accept(*s.step_);
            s.previous_ = std::move(previous);
            s.oldState_ = std::move(s.parameters_);
        }
        s.committed_ = true;
        s.pending_ = false;
        s.checked_ = false;
    }
    std::size_t CaseSession::plannedSteps() const noexcept {
        return impl_->cursor_ ? impl_->cursor_->plannedSteps() : 1;
    }
    std::size_t CaseSession::eventCount() const noexcept {
        const auto& s = *impl_;
        if (!s.evolutionPlan_) {
            return 0;
        }
        const auto& time = *s.definition().time_;
        return static_cast<std::size_t>(std::count_if(s.evolutionPlan_->events().begin(),
                                                      s.evolutionPlan_->events().end(),
                                                      [&](double t) { return t > time.start_ && t < time.end_; }));
    }
    const std::optional<TimeStep>& CaseSession::step() const noexcept { return impl_->step_; }
    const AssembledThermalModel& CaseSession::model() const noexcept { return *impl_->model_; }
    const ThermalPostprocessPlan& CaseSession::postprocess() const noexcept { return impl_->postprocess_; }
} // namespace emberfield::problem
