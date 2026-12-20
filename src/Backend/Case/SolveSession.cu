/**
 * @file src/Backend/Case/SolveSession.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理内存求解状态，不执行结果发布。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Pcg.cuh>
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/Preconditioner/BlockCholesky.cuh>
#include <Backend/Solver/Preconditioner/BlockSor.cuh>
#include <Backend/Solver/Preconditioner/BlockSsor.cuh>
#include <Backend/Solver/Preconditioner/Diagonal.cuh>
#include <algorithm>
#include <climits>
#include <cmath>

namespace emberfield::problem {
    namespace {
        std::unique_ptr<Solver<double, assembly::Index>> solver(const LinearOptions& o) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::solver", emberfield::NvtxColor::Yellow);
            if (o.maxIterations_ > INT_MAX) {
                throw std::length_error("迭代上限超出int");
            }
            const auto& pc = o.preconditioner_;
            (void)preconditionerName(pc.kind_);
            std::unique_ptr<Preconditioner<double, assembly::Index>> preconditioner;
            if (pc.kind_ == PreconditionerKind::Identity) {
                preconditioner = std::make_unique<Identity<double, assembly::Index>>();
            }
            else if (pc.kind_ == PreconditionerKind::Diagonal) {
                preconditioner = std::make_unique<DiagonalPreconditioner<double, assembly::Index>>();
            }
            else if (pc.kind_ == PreconditionerKind::BlockSor) {
                if (o.method_ == LinearMethod::Cg) {
                    throw std::invalid_argument("CG cannot use one-sided SOR");
                }
                if (pc.localSweeps_ > INT_MAX) {
                    throw std::length_error("Local sweeps exceed int");
                }
                BlockSorPreOptions<double> b;
                b.backward_ = pc.backward_;
                b.blockSize_ = pc.blockSize_;
                b.omega_ = pc.omega_;
                b.localSweeps_ = static_cast<int>(pc.localSweeps_);
                b.maxDeviceBytes_ = pc.maxDeviceBytes_;
                preconditioner = std::make_unique<BlockSor<double, assembly::Index>>(std::move(b));
            }
            else if (pc.kind_ == PreconditionerKind::BlockSsor) {
                if (pc.localSweeps_ != 1) {
                    throw std::invalid_argument("SSOR requires exactly one local sweep");
                }
                BlockSsorPreOptions<double> b;
                b.blockSize_ = pc.blockSize_;
                b.omega_ = pc.omega_;
                b.maxDeviceBytes_ = pc.maxDeviceBytes_;
                preconditioner = std::make_unique<BlockSsor<double, assembly::Index>>(std::move(b));
            }
            else {
                if (pc.localSweeps_ != 1 || pc.omega_ != 1) {
                    throw std::invalid_argument("Cholesky requires unit local sweep count and weight");
                }
                BlockCholeskyPreOptions b;
                b.blockSize_ = pc.blockSize_;
                b.maxDeviceBytes_ = pc.maxDeviceBytes_;
                preconditioner = std::make_unique<BlockCholesky<double, assembly::Index>>(std::move(b));
            }
            if (o.method_ == LinearMethod::Cg) {
                PcgSolverOptions<double> p;
                p.maxIterations_ = static_cast<int>(o.maxIterations_);
                p.relativeTolerance_ = o.relativeTolerance_;
                p.absoluteTolerance_ = o.absoluteTolerance_;
                return std::make_unique<Pcg<double, assembly::Index>>(p, std::move(preconditioner));
            }
            BiCgStabSolverOptions<double> p;
            p.maxIterations_ = static_cast<int>(o.maxIterations_);
            p.relativeTolerance_ = o.relativeTolerance_;
            p.absoluteTolerance_ = o.absoluteTolerance_;
            return std::make_unique<BiCgStab<double, assembly::Index>>(p, std::move(preconditioner));
        }
    } // namespace

    /**
     * @struct SolveSession::Impl
     * @brief 持有求解器、当前候选解和接受残差检查资源。
     */
    struct SolveSession::Impl {
        LinearOptions options_; //!< 固定配置。
        IterationObserver<double>* observer_; //!< 借用的线性迭代观察者。
        std::optional<double> ceiling_; //!< 当前专用求解器的绝对目标。
        std::unique_ptr<Solver<double, assembly::Index>> solver_; //!< 拥有求解器及其预条件资源。
        std::unique_ptr<linalg::IterationContext<double, assembly::Index>> acceptance_; //!< 真实残差检查计划。
        std::optional<std::size_t> revision_; //!< 成功绑定的矩阵修订。
        bool ready_{}, //!< 是否已成功准备求解状态。
            solved_{}; //!< 当前候选是否已收敛。
        std::optional<double> dt_; //!< 成功绑定的实际步长。
        Vector<double> candidate_, //!< 候选温度解。
            residual_; //!< 真实残差复核工作向量。

        /*!
         * @brief 根据固定配置创建会话内部的求解器。
         * @param[in] options 用于选择算法、预条件器和容差的配置。
         * @param[in,out] observer 可空的借用观察者。
         * @pre 观察者须覆盖订阅期间。
         * @note 无返回值。
         */
        explicit Impl(LinearOptions options, IterationObserver<double>* observer) :
            options_(options), observer_(observer), solver_(solver(options)) {
            solver_->setObserver(observer);
        }
    };

    SolveSession::SolveSession(LinearOptions options, IterationObserver<double>* observer) :
        impl_(std::make_unique<Impl>(options, observer)) {}

    SolveSession::~SolveSession() noexcept = default;

    void SolveSession::prepare(const systems::LinearSystem& system, std::size_t revision, std::optional<double> dt,
                               const Vector<double>* previous) {
        auto& s = *impl_;
        s.ready_ = s.solved_ = false;
        if (s.ceiling_) {
            s.revision_.reset();
            s.solver_ = solver(s.options_);
            s.solver_->setObserver(s.observer_);
            s.ceiling_.reset();
        }
        if (!s.revision_ || *s.revision_ != revision || s.dt_ != dt) {
            auto acceptance = std::make_unique<linalg::IterationContext<double, assembly::Index>>(system.matrix());
            s.revision_.reset();
            s.solver_->setup(system.matrix());
            s.acceptance_ = std::move(acceptance);
            s.revision_ = revision;
            s.dt_ = dt;
        }
        linalg::detail::OperationScope scope(system.rhs().deviceId());
        if (s.candidate_.size() != system.rhs().size() || s.candidate_.deviceId() != system.rhs().deviceId()) {
            s.candidate_ = Vector<double>(system.rhs().size());
            s.residual_ = Vector<double>(system.rhs().size());
        }
        if (previous && s.options_.initialGuess_ == InitialGuess::PreviousStep) {
            s.candidate_.copyDataFrom(*previous);
        }
        else {
            s.acceptance_->clear(s.candidate_);
        }
        s.ready_ = true;
    }

    double SolveSession::prepareCapped(const systems::LinearSystem& system, const Vector<double>& previous,
                                       double ceiling) {
        auto& s = *impl_;
        s.ready_ = s.solved_ = false;
        s.revision_.reset();
        if (!std::isfinite(ceiling) || ceiling <= 0) {
            throw std::invalid_argument("线性子问题的残差上限必须正有限");
        }
        linalg::detail::OperationScope scope(system.rhs().deviceId());
        auto acceptance = std::make_unique<linalg::IterationContext<double, assembly::Index>>(system.matrix());
        const double rhsNorm = acceptance->norm(system.rhs());
        if (!std::isfinite(rhsNorm)) {
            throw std::overflow_error("冻结系统右端范数不可表示");
        }
        const double target =
            std::min(ceiling, std::max(s.options_.absoluteTolerance_, s.options_.relativeTolerance_ * rhsNorm));
        if (s.ceiling_ != target) {
            auto options = s.options_;
            options.relativeTolerance_ = 0;
            options.absoluteTolerance_ = target;
            s.solver_ = solver(options);
            s.solver_->setObserver(s.observer_);
            s.ceiling_ = target;
        }
        s.solver_->setup(system.matrix());
        if (s.candidate_.size() != system.rhs().size() || s.candidate_.deviceId() != system.rhs().deviceId()) {
            s.candidate_ = Vector<double>(system.rhs().size());
            s.residual_ = Vector<double>(system.rhs().size());
        }
        if (s.options_.initialGuess_ == InitialGuess::PreviousStep) {
            s.candidate_.copyDataFrom(previous);
        }
        else {
            acceptance->clear(s.candidate_);
        }
        s.acceptance_ = std::move(acceptance);
        s.ready_ = true;
        return target;
    }

    SolveResult<double> SolveSession::solve(const Vector<double>& rhs) {
        auto& s = *impl_;
        if (!s.ready_) {
            throw std::logic_error("SolveSession requires successful prepare");
        }
        s.solved_ = false;
        auto result = s.solver_->apply(rhs, s.candidate_);
        s.solved_ = result.status_ == SolveStatus::Converged;
        return result;
    }

    double SolveSession::projectAndCheck(const Vector<double>& rhs, std::span<const std::uint64_t> dofs,
                                         std::span<const double> values) {
        auto& s = *impl_;
        if (!s.ready_ || !s.solved_) {
            throw std::logic_error("SolveSession requires convergence before projection");
        }
        s.candidate_ = systems::projectTemperatureState(s.candidate_, dofs, values);
        s.acceptance_->residual(rhs, s.candidate_, s.residual_);
        return s.acceptance_->norm(s.residual_);
    }

    double SolveSession::tolerance(const Vector<double>& rhs) {
        if (!impl_->ready_) {
            throw std::logic_error("SolveSession requires successful prepare");
        }
        if (impl_->ceiling_) {
            return *impl_->ceiling_;
        }
        return std::max(impl_->options_.absoluteTolerance_,
                        impl_->options_.relativeTolerance_ * impl_->acceptance_->norm(rhs));
    }

    const Vector<double>& SolveSession::candidate() const noexcept { return impl_->candidate_; }
} // namespace emberfield::problem
