/** @file SolveSession.cu @brief 管理内存求解状态，不执行结果发布。 */
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Cg.cuh>
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/Preconditioner/BlockRelaxation.cuh>
#include <Backend/Solver/Preconditioner/DiagonalPreconditioner.cuh>
#include <algorithm>
#include <climits>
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
            else {
                if (o.method_ == LinearMethod::Cg && pc.kind_ == PreconditionerKind::BlockSor) {
                    throw std::invalid_argument("CG cannot use one-sided SOR");
                }
                if (pc.localSweeps_ > INT_MAX) {
                    throw std::length_error("Local sweeps exceed int");
                }
                BlockRelaxationOptions<double> b;
                b.method_ = pc.kind_ == PreconditionerKind::BlockSor
                    ? (pc.backward_ ? LocalRelaxation::BackwardSor : LocalRelaxation::ForwardSor)
                    : pc.kind_ == PreconditionerKind::BlockSsor ? LocalRelaxation::Ssor
                                                                : LocalRelaxation::Cholesky;
                b.blockSize_ = pc.blockSize_;
                b.omega_ = pc.omega_;
                b.localSweeps_ = static_cast<int>(pc.localSweeps_);
                b.maxDeviceBytes_ = pc.maxDeviceBytes_;
                preconditioner = std::make_unique<BlockRelaxation<double, assembly::Index>>(b);
            }
            if (o.method_ == LinearMethod::Cg) {
                CgOptions<double> p;
                p.maxIterations_ = static_cast<int>(o.maxIterations_);
                p.relativeTolerance_ = o.relativeTolerance_;
                p.absoluteTolerance_ = o.absoluteTolerance_;
                return std::make_unique<Cg<double, assembly::Index>>(p, std::move(preconditioner));
            }
            BiCgStabOptions<double> p;
            p.maxIterations_ = static_cast<int>(o.maxIterations_);
            p.relativeTolerance_ = o.relativeTolerance_;
            p.absoluteTolerance_ = o.absoluteTolerance_;
            return std::make_unique<BiCgStab<double, assembly::Index>>(p, std::move(preconditioner));
        }
    } // namespace
    struct SolveSession::Impl {
        LinearOptions options_; ///< 固定配置。
        std::unique_ptr<Solver<double, assembly::Index>> solver_; ///< 拥有求解器及其预条件资源。
        std::unique_ptr<linalg::IterationContext<double, assembly::Index>> acceptance_; ///< 真实残差检查计划。
        std::optional<std::size_t> revision_; ///< 成功绑定的矩阵修订。
        bool ready_{}, solved_{}; ///< 成功准备与收敛状态。
        std::optional<double> dt_; ///< 成功绑定的实际步长。
        Vector<double> candidate_, residual_; ///< 候选及复核工作区，不与调用者历史状态别名。
        explicit Impl(LinearOptions options, IterationObserver<double>* observer) :
            options_(options), solver_(solver(options)) {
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
        return std::max(impl_->options_.absoluteTolerance_,
                        impl_->options_.relativeTolerance_ * impl_->acceptance_->norm(rhs));
    }
    const Vector<double>& SolveSession::candidate() const noexcept { return impl_->candidate_; }
} // namespace emberfield::problem
