/**
 * @file src/Frontend/Run.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 正式稳态/瞬态运行编排，不在求解器内部执行文件操作。
 *
 * @details 加载配置及网格，建立内存算例和归档会话。候选通过求解及真实残差复核后才能发布，发布完成后提交候选状态。
 */

/**
 * @namespace emberfield::problem
 * @brief 定义热传导算例、并编排其准备、计算与运行事件。
 */

#include <Backend/Case/Session.cuh>
#include <Backend/Case/System.cuh>
#include <Backend/Case/Temporal.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Frontend/IO/Case/Case.cuh>
#include <Frontend/IO/Mesh/Msh.cuh>
#include <Frontend/IO/Result/Archive.cuh>
#include <Frontend/Run.cuh>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include "CLI/Console.cuh"
#include "IO/Case/Utf8Path.cuh"

namespace emberfield::problem {
    namespace {
        using Clock = std::chrono::steady_clock;

        /*!
         * @brief 完成阶段墙钟秒数。
         * @param[in] start 起点。
         * @pre 单调时钟。
         * @return 秒数。
         * @code
         * auto t=elapsed(start);
         * @endcode
         */
        double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

        /*!
         * @brief 输出带严重性和定位信息的输入诊断。
         * @param[in] observer 借用呈现端。
         * @param[in] d 诊断集合。
         * @pre 无。
         * @note 无返回值，文本不作为机器协议。
         * @code
         * diagnostics(d);
         * @endcode
         */
        void diagnostics(const Diagnostics& d, RunObserver& observer) {
            std::ostringstream text;
            for (const auto& x : d.entries()) {
                text << (x.severity_ == Severity::Error ? "[错误] " : "[警告] ") << x.code_ << ": " << x.message_;
                if (!x.path_.empty()) {
                    text << " (" << x.path_ << ')';
                }
                if (!x.source_.empty()) {
                    text << " @ " << x.source_;
                    if (x.line_) {
                        text << ':' << *x.line_;
                        if (x.column_) {
                            text << ':' << *x.column_;
                        }
                    }
                }
                text << '\n';
                if (!x.suggestion_.empty()) {
                    text << "         建议: " << x.suggestion_ << '\n';
                }
            }
            if (d.omitted() != 0) {
                text << "[提示] 还有 " << d.omitted() << " 条诊断未显示，请调整诊断预算\n";
            }
            observer.onEvent({.kind_ = RunEventKind::Message, .message_ = text.str(), .error_ = true});
        }

        /*!
         * @brief 输出成功准备的算例与矩阵规模。
         * @param[in] observer 借用呈现端。
         * @param[in] input 配置路径。
         * @param[in] binding 活动网格与定义。
         * @param[in] model 已组装模型。
         * @pre binding和model同源。
         * @note 无返回值。
         * @code
         * printCaseSummary(input,bound.data(),model);
         * @endcode
         */
        void printCaseSummary(const std::filesystem::path& input, const BindingData& binding,
                              const AssembledThermalModel& model, const io::CaseDocument& document,
                              RunObserver& observer) {
            std::ostringstream text;
            const auto& c = binding.definition_;
            text << "[算例] " << (c.name_.empty() ? io::detail::pathUtf8(input.stem()) : c.name_) << '\n'
                 << "  分析         " << (c.analysis_.type_ == AnalysisType::Steady ? "稳态" : "瞬态") << " / "
                 << (c.analysis_.space_ == SpaceModel::Planar2d ? "二维平面" : "三维实体") << '\n'
                 << "  网格         " << io::detail::pathUtf8(document.mesh_.path_) << '\n'
                 << "  规模         " << binding.mesh_->data().nodes_.size() << " 节点 / " << binding.active_.size()
                 << " 活动单元 / " << model.spatial().rowCount() << " DOF / " << model.spatial().nonZeroCount()
                 << " nnz\n"
                 << "  求解器       " << (c.linearSolver_.method_ == LinearMethod::Cg ? "CG" : "BiCGStab") << " + "
                 << preconditionerName(c.linearSolver_.preconditioner_.kind_)
                 << ", rtol=" << c.linearSolver_.relativeTolerance_ << ", atol=" << c.linearSolver_.absoluteTolerance_
                 << '\n';
            if (c.time_) {
                text << "  时间         [" << c.time_->start_ << ", " << c.time_->end_ << "] s, dt=" << c.time_->step_
                     << " s (后向 Euler)\n";
            }
            text << "\n[进度] 温度范围单位 K；完整逐步记录见 steps.csv\n" << std::flush;
            observer.onEvent({.kind_ = RunEventKind::Message, .message_ = text.str()});
        }

        /*!
         * @brief 展示已发布状态的简短进度，不替代结构化结果。
         * @param[in] observer 借用呈现端。
         * @param[in] record 状态记录。
         * @param[in] minimumK 最低温度。
         * @param[in] maximumK 最高温度。
         * @pre 数值有限且状态已发布。
         * @note 无返回值。
         * @code
         * printProgress(record,minK,maxK);
         * @endcode
         */
        void printProgress(const problem::StepRecord& record, double minimumK, double maximumK, RunObserver& observer) {
            std::ostringstream text;
            std::ostringstream line;
            line << "  [" << std::setw(6) << record.step_ << "]";
            if (record.time_) {
                line << " t=" << std::scientific << std::setprecision(3) << *record.time_ << " s";
            }
            if (record.solve_) {
                line << "  iter=" << record.solve_->iterations_;
            }
            if (record.acceptedResidual_) {
                line << "  |r|=" << std::scientific << std::setprecision(3) << *record.acceptedResidual_;
            }
            line << "  T=[" << std::fixed << std::setprecision(3) << minimumK << ", " << maximumK << "]";
            if (record.kind_ == "initial") {
                line << "  初态";
            }
            text << line.str() << '\n' << std::flush;
            observer.onEvent({.kind_ = RunEventKind::Message, .message_ = text.str()});
        }

        /*!
         * @brief 数值状态的稳定字符串。
         * @param[in] status 求解终止状态。
         * @pre 枚举有效。
         * @return 机器字符串。
         * @code
         * auto
         * s=statusName(status);
         * @endcode
         */
        std::string statusName(SolveStatus status) {
            switch (status) {
            case SolveStatus::Converged:
                return "converged";
            case SolveStatus::MaxIterations:
                return "maxIterations";
            case SolveStatus::Breakdown:
                return "breakdown";
            case SolveStatus::NonFinite:
                return "nonFinite";
            }
            return "error";
        }
    } // namespace

    /*!
     * @brief 同步数值运行内部实现，外层负责资源销毁后的Finished通知。
     * @param[in] input 算例。
     * @param[in] output 输出目录。
     * @param[in] interrupted 可空信号标志。
     * @param[in] limits 预算。
     * @param[in] observer 借用呈现端。
     * @param[in] control 可空原子取消器。
     * @pre 同公开运行入口。
     * @return 同公开退出码。
     * @code
     * auto result=runCaseImpl(in,out,nullptr,limits,sink,nullptr);
     * @endcode
     */
    static int runCaseImpl(const std::filesystem::path& input, const std::filesystem::path& output,
                           const volatile std::sig_atomic_t* interrupted, const ResourceLimits& limits,
                           RunObserver& observer, RunControl* control) {
        const auto cancelled = [&] { return (interrupted && *interrupted) || (control && control->cancelled()); };
        const auto checkpoint = [&] {
            if (cancelled()) {
                throw std::runtime_error("用户请求中断");
            }
        };
        const auto phase = [&](RunStage stage) {
            checkpoint();
            observer.onEvent({.kind_ = RunEventKind::Stage, .stage_ = stage});
        };
        const auto message = [&](const std::string& text, bool error = false) {
            observer.onEvent({.kind_ = RunEventKind::Message, .message_ = text, .error_ = error});
        };
        EMBERFIELD_NVTX_SCOPE("emberfield::problem::runCase");
        const auto started = Clock::now();
        std::unique_ptr<io::ResultArchive> archive;
        bool outputStage = false, solveCompleted = false;
        try {
            phase(RunStage::Loading);
            message("[准备] 读取算例与网格\n");
            auto stage = Clock::now();
            auto loaded = io::loadCase(input, limits.case_, limits.output_);
            diagnostics(loaded.diagnostics_, observer);
            if (!loaded.definition_) {
                return 2;
            }
            loaded.definition_->publication_.directory_ = std::filesystem::absolute(output).lexically_normal();
            auto msh = io::loadMsh(loaded.definition_->mesh_.path_, limits.mesh_);
            const double inputS = elapsed(stage);
            phase(RunStage::Preparing);
            message("[准备] 绑定区域并建立温度自由度\n");
            stage = Clock::now();
            auto preparation =
                prepareCase(*loaded.definition_, std::make_shared<const mesh::Mesh>(std::move(msh.mesh_)), limits);
            for (const auto& item : preparation.diagnostics_) {
                diagnostics(item.diagnostics_, observer);
            }
            if (!preparation.prepared_) {
                return 2;
            }
            const auto& binding = preparation.prepared_->bound();
            CaseSession session(preparation.prepared_, limits.assembly_, &observer, &observer);
            const double preparationS = elapsed(stage);
            phase(RunStage::Assembling);
            message("[准备] 计算单元贡献并组装稀疏矩阵\n");
            stage = Clock::now();
            const auto& c = *loaded.definition_;
            try {
                session.assemble();
            }
            catch (const CaseScheduleError& error) {
                message(std::string("[错误] TIME_STEP_BUDGET: ") + error.what() + "\n", true);
                return 2;
            }
            double assemblyS = elapsed(stage);
            phase(RunStage::Saving);
            message("[准备] 创建结果目录\n");
            stage = Clock::now();
            outputStage = true;
            archive = std::make_unique<io::ResultArchive>(
                output, input, io::makeArchiveMetadata(c, session.model(), session.postprocess()));
            if (c.time_) {
                archive->timeEvaluation(session.eventCount(), session.plannedSteps());
            }
            for (const auto& d : loaded.diagnostics_.entries()) {
                archive->addDiagnostic(d, "input");
            }
            for (const auto& item : preparation.diagnostics_) {
                for (const auto& diagnostic : item.diagnostics_.entries()) {
                    archive->addDiagnostic(diagnostic, item.stage_);
                }
            }
            outputStage = false;
            archive->timing("input", inputS);
            archive->timing("preparation", preparationS);
            archive->timing("assembly", assemblyS);
            double outputS = elapsed(stage), setupS = 0, solveS = 0, postprocessS = 0;
            printCaseSummary(input, binding->data(), session.model(), *loaded.definition_, observer);
            const auto meshPath = io::detail::pathUtf8(c.mesh_.path_);
            const auto caseName = c.name_.empty() ? io::detail::pathUtf8(input.stem()) : c.name_;
            const auto solverLabel =
                std::string(c.linearSolver_.method_ == LinearMethod::Cg ? "CG + " : "BiCGStab + ") +
                std::string(preconditionerName(c.linearSolver_.preconditioner_.kind_));
            CaseSummary summary{caseName,
                                meshPath,
                                c.time_ ? "Transient / Backward Euler" : "Steady",
                                solverLabel,
                                binding->data().mesh_->data().nodes_.size(),
                                binding->data().active_.size(),
                                session.model().spatial().rowCount(),
                                session.model().spatial().nonZeroCount(),
                                c.linearSolver_.relativeTolerance_,
                                c.linearSolver_.absoluteTolerance_};
            const auto totalSteps = session.plannedSteps();
            observer.onEvent({.kind_ = RunEventKind::Metadata, .summary_ = summary, .totalSteps_ = totalSteps});
            const auto stride = c.time_ ? std::max<std::size_t>(1, (totalSteps + 23) / 24) : 1;
            if (c.time_ && hasTimeDependentFields(c)) {
                std::ostringstream text;
                text << "  时间采样     步末表达式求值 / 区间端点对齐 / " << totalSteps << " 实际步\n";
                message(text.str());
            }
            std::size_t completedSteps = 0;
            // 候选经规定值投影和真实残差复核后才接受；历史状态保留至后处理完成。
            auto advance = [&](problem::StepRecord record, bool final) -> bool {
                EMBERFIELD_NVTX_SCOPE("emberfield::problem::runCase/advance");
                if (cancelled()) {
                    throw std::runtime_error("用户请求中断");
                }
                try {
                    phase(RunStage::SettingUp);
                    auto tick = Clock::now();
                    session.setupSolve();
                    record.setupS_ = elapsed(tick);
                    setupS += record.setupS_;
                    tick = Clock::now();
                    phase(RunStage::Solving);
                    if (session.needsPicard()) {
                        const auto report = session.solveNonlinear(cancelled);
                        record.solve_ = report.linear_;
                        record.solveS_ = elapsed(tick);
                        if (report.status_ == thermal::PicardStatus::cancelled) {
                            throw std::runtime_error("用户请求中断");
                        }
                        if (report.status_ != thermal::PicardStatus::converged) {
                            record.kind_ = "failedAttempt";
                            record.status_ = report.status_ == thermal::PicardStatus::stalled ? "stalled"
                                : report.status_ == thermal::PicardStatus::iterationLimit     ? "iterationLimit"
                                                                                              : "linearFailure";
                            record.errorCode_ = "NONLINEAR_SOLVER_FAILED";
                            outputStage = true;
                            archive->publishStep(record, nullptr, false);
                            archive->finish(false, record.errorCode_, "变物性 Picard 求解未收敛");
                            outputStage = false;
                            message("[错误] 变物性 Picard 求解未收敛 (" + record.status_ + ")\n", true);
                            return false;
                        }
                        record.status_ = "converged";
                    }
                    else {
                        record.solve_ = session.solve();
                        record.status_ = statusName(record.solve_->status_);
                    }
                    record.solveS_ = elapsed(tick);
                    solveS += record.solveS_;
                    if (!session.needsPicard() && record.solve_->status_ != SolveStatus::Converged) {
                        record.kind_ = "failedAttempt";
                        record.errorCode_ = "SOLVER_FAILED";
                        outputStage = true;
                        archive->publishStep(record, nullptr, false);
                        archive->finish(false, record.errorCode_, "线性求解未收敛");
                        outputStage = false;
                        {
                            std::ostringstream text;
                            text << "[错误] 第 " << record.step_ << " 步线性求解未收敛 (" << record.status_ << ")\n";
                            message(text.str(), true);
                        }
                        return {};
                    }
                    phase(RunStage::Checking);
                    tick = Clock::now();
                    const auto [residual, tolerance] = session.check();
                    record.acceptedResidual_ = residual;
                    setupS += elapsed(tick);
                    if (!std::isfinite(*record.acceptedResidual_) || *record.acceptedResidual_ > tolerance) {
                        record.kind_ = "failedAttempt";
                        record.status_ = "error";
                        record.errorCode_ = "ACCEPTANCE_RESIDUAL";
                        outputStage = true;
                        archive->publishStep(record, nullptr, false);
                        archive->finish(false, record.errorCode_, "规定温度投影后真实残差未达标");
                        outputStage = false;
                        {
                            std::ostringstream text;
                            text << "[错误] 第 " << record.step_ << " 步接受残差未达标\n";
                            message(text.str(), true);
                        }
                        return {};
                    }
                    observer.onEvent({.kind_ = RunEventKind::SolveAccepted,
                                      .step_ = record.step_,
                                      .acceptedResidual_ = record.acceptedResidual_});
                    if (!session.needsPicard()) {
                        archive->accepted(record.step_, record.time_);
                    }
                    phase(RunStage::Postprocessing);
                    tick = Clock::now();
                    const bool saveFrame =
                        io::shouldSave(c.publication_, c.time_.has_value(), record.step_, final, false);
                    auto fields = session.fields(saveFrame);
                    if (session.needsPicard()) {
                        if (cancelled()) {
                            throw std::runtime_error("用户请求中断");
                        }
                        archive->accepted(record.step_, record.time_);
                    }
                    record.postprocessS_ = elapsed(tick);
                    postprocessS += record.postprocessS_;
                    outputStage = true;
                    tick = Clock::now();
                    phase(RunStage::Saving);
                    archive->publishStep(record, &fields, saveFrame);
                    outputS += elapsed(tick);
                    outputStage = false;
                    if (!c.time_ || record.step_ == 1 || final || record.step_ % stride == 0) {
                        printProgress(record, fields.minimumK_, fields.maximumK_, observer);
                    }
                    return true;
                }
                catch (...) {
                    if (!outputStage) {
                        record.kind_ = "failedAttempt";
                        record.status_ = "error";
                        record.errorCode_ = "RUN_ERROR";
                        try {
                            outputStage = true;
                            archive->publishStep(record, nullptr, false);
                            outputStage = false;
                        }
                        catch (const std::exception& failure) {
                            {
                                std::ostringstream text;
                                text << "[错误] 记录失败尝试失败: " << failure.what() << '\n';
                                message(text.str(), true);
                            }
                        }
                    }
                    throw;
                }
            };
            if (!c.time_) {
                problem::StepRecord record;
                observer.onEvent({.kind_ = RunEventKind::StepStarted, .totalSteps_ = totalSteps});
                phase(RunStage::BuildingSystem);
                session.beginStep();
                session.buildSystem();
                if (!advance(record, true)) {
                    return 3;
                }
                session.commitStep();
                observer.onEvent({.kind_ = RunEventKind::StepCommitted, .step_ = 1, .totalSteps_ = totalSteps});
            }
            else {
                double time = c.time_->start_;
                archive->accepted(0, time);
                problem::StepRecord record;
                record.kind_ = "initial";
                record.status_ = "provided";
                record.time_ = time;
                stage = Clock::now();
                const bool saveInitial = io::shouldSave(c.publication_, true, 0, false, true);
                auto fields = session.fields(saveInitial, true);
                record.postprocessS_ = elapsed(stage);
                postprocessS += record.postprocessS_;
                outputStage = true;
                stage = Clock::now();
                archive->publishStep(record, &fields, saveInitial);
                outputS += elapsed(stage);
                outputStage = false;
                printProgress(record, fields.minimumK_, fields.maximumK_, observer);
                while (auto step = session.nextStep()) {
                    EMBERFIELD_NVTX_SCOPE("emberfield::problem::runCase/timeStep");
                    if (cancelled()) {
                        throw std::runtime_error("用户请求中断");
                    }
                    record = problem::StepRecord{};
                    record.step_ = step->index_;
                    record.time_ = step->end_;
                    record.dt_ = step->duration_;
                    observer.onEvent({.kind_ = RunEventKind::StepStarted,
                                      .step_ = step->index_,
                                      .totalSteps_ = totalSteps,
                                      .time_ = record.time_,
                                      .dt_ = record.dt_});
                    phase(RunStage::Assembling);
                    try {
                        stage = Clock::now();
                        session.beginStep();
                        phase(RunStage::BuildingSystem);
                        session.buildSystem();
                        assemblyS += elapsed(stage);
                        archive->timing("assembly", assemblyS);
                    }
                    catch (...) {
                        record.kind_ = "failedAttempt";
                        record.status_ = "error";
                        record.errorCode_ = "TIME_ASSEMBLY_ERROR";
                        outputStage = true;
                        archive->publishStep(record, nullptr, false);
                        outputStage = false;
                        throw;
                    }
                    if (!advance(record, step->end_ == c.time_->end_)) {
                        return 3;
                    }
                    session.commitStep();
                    completedSteps = step->index_;
                    observer.onEvent({.kind_ = RunEventKind::StepCommitted,
                                      .step_ = completedSteps,
                                      .totalSteps_ = totalSteps,
                                      .time_ = record.time_,
                                      .dt_ = record.dt_});
                }
            }
            phase(RunStage::Finalizing);
            solveCompleted = true;
            archive->timing("solverSetup", setupS);
            archive->timing("solve", solveS);
            archive->timing("postprocess", postprocessS);
            archive->timing("output", outputS);
            archive->timing("total", elapsed(started));
            outputStage = true;
            archive->finish(true);
            outputStage = false;
            {
                std::ostringstream text;
                text << "\n[完成] " << (c.time_ ? "瞬态" : "稳态");
                message(text.str());
            }
            if (c.time_) {
                {
                    std::ostringstream text;
                    text << "，共 " << completedSteps << " 步";
                    message(text.str());
                }
            }
            {
                std::ostringstream text;
                text << "\n  用时         " << std::fixed << std::setprecision(3) << elapsed(started) << " s\n"
                     << "  结果         " << io::detail::pathUtf8(output) << "\n"
                     << "  摘要         " << io::detail::pathUtf8(output / "run-summary.json") << '\n';
                message(text.str());
            }
            return 0;
        }
        catch (const std::exception& e) {
            {
                std::ostringstream text;
                text << "[错误] " << e.what() << '\n';
                message(text.str(), true);
            }
            if (archive) {
                try {
                    archive->timing("total", elapsed(started));
                    const bool wasCancelled = cancelled();
                    archive->finish(solveCompleted,
                                    outputStage        ? "OUTPUT_IO"
                                        : wasCancelled ? "USER_INTERRUPTED"
                                                       : "RUN_ERROR",
                                    e.what(), outputStage, wasCancelled);
                }
                catch (const std::exception& nested) {
                    {
                        std::ostringstream text;
                        text << "[错误] 终结摘要失败: " << nested.what() << '\n';
                        message(text.str(), true);
                    }
                }
            }
            return cancelled() ? 130 : 1;
        }
    }

    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted, const ResourceLimits& limits) {
        return runCase(input, output, interrupted, limits, nullptr, nullptr);
    }

    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted, const ResourceLimits& limits, RunObserver* observer,
                RunControl* control) {
        cli::ConsolePresenter console;
        auto& sink = observer ? *observer : static_cast<RunObserver&>(console);
        const auto started = Clock::now();
        const int result = runCaseImpl(input, output, interrupted, limits, sink, control);
        sink.onEvent({.kind_ = RunEventKind::Finished,
                      .stage_ = result == 0 ? RunStage::Completed
                          : result == 130   ? RunStage::Cancelled
                                            : RunStage::Failed,
                      .elapsedS_ = elapsed(started),
                      .exitCode_ = result});
        return result;
    }
} // namespace emberfield::problem
