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
#include <charconv>
#include <cmath>
#include <numeric>
#include "StepSystemCache.cuh"

namespace emberfield::problem {
    namespace {
        ScalarFunction materialProgram(const MaterialField& field) {
            if (const auto* expression = std::get_if<expression::PreparedFunction>(&field)) {
                return ScalarFunction(*expression);
            }
            char digits[64];
            const auto [end, error] =
                std::to_chars(digits, digits + sizeof(digits), std::get<ConstantScalar>(field).value_);
            if (error != std::errc{}) {
                throw std::logic_error("无法转换常量材料程序");
            }
            return ScalarFunction("T", std::string_view(digits, end));
        }

        std::unique_ptr<systems::CandidateEvaluation>
        prepareCandidate(const AssembledThermalModel& model, std::span<const double> prescribed,
                         std::optional<systems::CandidateHistory> history) {
            const auto& plan = *model.plan();
            const auto& p = *plan.prepared();
            const auto& definition = p.bound()->data().definition_;
            const auto& indices = p.conditions()->materialIndices();
            std::vector<std::size_t> mapping(definition.materials_.size(), definition.materials_.size());
            std::vector<ScalarFunction> programs;
            const auto used = std::min(indices.size(), definition.materials_.size());
            programs.reserve(emberfield::detail::checkedProduct(used, 2));
            std::vector<systems::CandidateMaterialInput> materials;
            materials.reserve(used);
            constexpr std::array fullRange{0., std::numeric_limits<double>::max()};
            for (auto id : indices) {
                if (mapping[id] != definition.materials_.size()) {
                    continue;
                }
                mapping[id] = materials.size();
                const auto& material = definition.materials_[id];
                const auto& conductivity = programs.emplace_back(materialProgram(material.conductivity_));
                systems::CandidateMaterialInput input{conductivity, material.conductivityRange_.value_or(fullRange)};
                if (history) {
                    const bool specific = material.specificHeat_.has_value();
                    input.capacity_ = &programs.emplace_back(
                        materialProgram(specific ? *material.specificHeat_ : *material.volumetricHeatCapacity_));
                    input.capacityRange_ =
                        (specific ? material.specificHeatRange_ : material.volumetricHeatCapacityRange_)
                            .value_or(fullRange);
                    if (specific) {
                        input.capacityRepresentation_ = thermal::CapacityRepresentation::specific;
                        input.density_ = evaluate(*material.density_);
                    }
                }
                materials.push_back(input);
            }

            std::vector<fem::CellIntegrationData> tables;
            tables.reserve(indices.size());
            std::vector<systems::CandidateCellInput> cells;
            cells.reserve(indices.size());
            const auto scale = definition.analysis_.thickness_.value_or(1);
            for (std::size_t i = 0; i < indices.size(); ++i) {
                const auto& t = tables.emplace_back(fem::evaluateCellIntegration(p.geometry(), i, 2));
                cells.push_back({{t.dofCount(),
                                  t.pointCount(),
                                  t.dimension(),
                                  t.exactDegree(),
                                  t.physicalWeights(),
                                  t.values(),
                                  t.gradients(),
                                  p.space()->cells()[i],
                                  {}},
                                 mapping[indices[i]],
                                 scale});
            }
            const auto& limits = plan.options();
            const auto batch = std::min({limits.batchElements_, limits.gpuLimits_.maxElements_,
                                         limits.gpuLimits_.maxScalars_ / (p.space()->dimension() == 2 ? 18u : 48u),
                                         static_cast<std::size_t>(std::numeric_limits<int>::max())});
            return std::make_unique<systems::CandidateEvaluation>(plan.plan(), cells, materials, model.spatial(),
                                                                  model.load(), p.conditions()->constraints().dofs(),
                                                                  prescribed, history, batch);
        }

        double steadyInitialTemperature(const PreparedThermalCase& prepared) {
            const auto& def = prepared.bound()->data().definition_;
            if (def.nonlinearSolver_.initialTemperature_) {
                return *def.nonlinearSolver_.initialTemperature_;
            }
            const auto& prescribed = prepared.conditions()->constraints().temperatures();
            if (!prescribed.empty()) {
                const auto [low, high] = std::ranges::minmax_element(prescribed);
                return std::midpoint(*low, *high);
            }
            double low = INFINITY, high = 0;
            for (const auto& term : prepared.conditions()->naturalTerms()) {
                const auto& boundary = def.boundaries_[term.definitionIndex()].value_;
                if (const auto* h = std::get_if<ConvectionBoundary>(&boundary); h && evaluate(h->coefficient_) > 0) {
                    const auto ambient = evaluate(h->ambientTemperature_);
                    low = std::min(low, ambient);
                    high = std::max(high, ambient);
                }
            }
            if (!std::isfinite(low)) {
                throw std::domain_error("无法为未锚定的稳态问题确定初猜");
            }
            return std::midpoint(low, high);
        }
    } // namespace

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
        IterationObserver<double>* iteration_; //!< 变物性线性子问题的观察者。
        std::unique_ptr<systems::CandidateEvaluation> evaluator_; //!< 当前物理步的变物性工作区。
        std::optional<PicardStepResult> nonlinear_; //!< 最新步内结果。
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
            solve_(prepared_->bound()->data().definition_.linearSolver_, iteration), iteration_(iteration) {}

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
        if (!s.definition().time_ && !needsPicard()) {
            s.model_ = assembleThermalModel(buildThermalAssemblyPlan(s.prepared_, s.options_), s.progress_);
            return;
        }
        s.evolutionPlan_ = buildThermalEvolutionPlan(s.prepared_, s.options_);
        if (!s.definition().time_) {
            s.evolution_.emplace(s.evolutionPlan_, s.progress_);
            s.model_ = s.evolution_->assemble(evaluateThermalState(s.evolutionPlan_, 0)).model();
            return;
        }
        try {
            s.cursor_.emplace(s.evolutionPlan_);
        }
        catch (const std::exception& error) {
            throw CaseScheduleError(error.what());
        }
        s.oldState_ = evaluateThermalState(s.evolutionPlan_, s.definition().time_->start_);
        s.evolution_.emplace(s.evolutionPlan_, s.progress_);
        s.numeric_ = s.evolution_->assemble(*s.oldState_);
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
            s.numeric_ = s.evolution_->assemble(*s.parameters_);
            s.model_ = s.numeric_->model();
        }
        s.system_.reset();
        s.evaluator_.reset();
        s.nonlinear_.reset();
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
        if (needsPicard()) {
            if (!s.cursor_ && !checkThermalSolvability(*s.model_).canBuildSystem()) {
                throw std::domain_error("变物性稳态的每个连通分量都须有温度或正对流锚定");
            }
            const auto& fixed = s.prepared_->conditions()->constraints();
            const auto& prescribed = s.parameters_ ? s.parameters_->constraints() : fixed.temperatures();
            std::optional<systems::CandidateHistory> history;
            if (s.step_) {
                history.emplace(systems::CandidateHistory{s.previous_, s.step_->duration_});
            }
            s.evaluator_ = prepareCandidate(*s.model_, prescribed, history);
        }
        else if (s.cursor_) {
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
        if (!needsPicard()) {
            s.solve_.prepare(*s.system_, s.numeric_ ? s.numeric_->matrixRevision() : 0,
                             s.step_ ? std::optional<double>(s.step_->duration_) : std::nullopt,
                             s.cursor_ ? &s.previous_ : nullptr);
        }
        s.solvePrepared_ = true;
    }

    SolveResult<double> CaseSession::solve() {
        auto& s = *impl_;
        if (!s.pending_ || !s.solvePrepared_ || s.solved_ || needsPicard()) {
            throw std::logic_error("Candidate solver must be prepared before solve");
        }
        auto result = s.solve_.solve(s.system_->rhs());
        s.solved_ = result.status_ == SolveStatus::Converged;
        return result;
    }

    bool CaseSession::needsPicard() const noexcept { return impl_->prepared_->needsPicard(); }

    thermal::PicardReport CaseSession::solveNonlinear(const std::function<bool()>& cancelled) {
        auto& s = *impl_;
        if (!needsPicard() || !s.pending_ || !s.solvePrepared_ || s.solved_) {
            throw std::logic_error("变物性候选尚未准备或已收敛");
        }
        const auto& def = s.definition();
        const auto& constraints = s.prepared_->conditions()->constraints();
        const auto& prescribed = s.parameters_ ? s.parameters_->constraints() : constraints.temperatures();
        std::optional<Vector<double>> steadyInitial;
        if (!s.cursor_) {
            const std::vector<double> values(s.prepared_->space()->dofCount(), steadyInitialTemperature(*s.prepared_));
            steadyInitial.emplace(values);
        }
        const auto& options = def.nonlinearSolver_;
        s.nonlinear_.emplace(solvePicardStep(
            *s.evaluator_, steadyInitial ? *steadyInitial : s.previous_, constraints.dofs(), prescribed,
            def.linearSolver_,
            {options.relativeTolerance_, options.absoluteTolerance_, options.maxIterations_, options.relaxation_},
            cancelled, s.iteration_));
        s.solved_ = s.nonlinear_->temperature_.has_value();
        return s.nonlinear_->report_;
    }

    std::pair<double, double> CaseSession::check() {
        auto& s = *impl_;
        if (!s.pending_ || !s.solved_) {
            throw std::logic_error("Candidate must converge before check");
        }
        if (s.nonlinear_) {
            const auto& report = s.nonlinear_->report_;
            s.checked_ = true;
            return {report.residual_->freeNorm_ + report.residual_->enthalpyPowerError_, report.threshold_};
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
        const auto& temperature = s.nonlinear_ ? *s.nonlinear_->temperature_ : s.solve_.candidate();
        auto result = s.numeric_
            ? s.postprocess_.evaluate(*s.numeric_, temperature, &s.previous_, &*s.oldState_, s.step_->duration_,
                                      s.step_->index_, false, includeFrame)
            : s.postprocess_.evaluate(*s.model_, temperature, nullptr, {}, 0, {}, false, includeFrame);
        s.postprocessed_ = true;
        return result;
    }

    void CaseSession::commitStep() {
        auto& s = *impl_;
        if (!s.pending_ || !s.checked_ || !s.postprocessed_) {
            throw std::logic_error("Candidate must pass check and postprocess before commit");
        }
        if (s.cursor_) {
            if (s.nonlinear_) {
                s.cursor_->accept(*s.step_);
                s.previous_ = std::move(*s.nonlinear_->temperature_);
            }
            else {
                auto previous = s.solve_.candidate();
                s.cursor_->accept(*s.step_);
                s.previous_ = std::move(previous);
            }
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
        if (!s.evolutionPlan_ || !s.definition().time_) {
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
