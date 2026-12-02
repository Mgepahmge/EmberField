/**
 * @file include/Backend/Solver/Smoother/Krylov.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 以有限迭代预算执行 CG 或 BiCGStab 平滑。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Shared/KrylovWorkspace.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>

namespace emberfield {
    /** @brief CG 平滑的独立迭代配置。 */
    template <linalg::Scalar T>
    struct CgSmrOptions {
        int maxIterations_{2}; //!< 单次平滑的校正预算。
        T absoluteTolerance_{0}; //!< 真实残差达到该阈值时提前结束。
        int residualRefreshInterval_{50}; //!< 残差刷新周期。
    };

    /** @brief BiCGStab 平滑的独立迭代配置。 */
    template <linalg::Scalar T>
    struct BiCgStabSmrOptions {
        int maxIterations_{2}; //!< 单次平滑的迭代预算。
        T absoluteTolerance_{0}; //!< 真实残差达到该阈值时提前结束。
        int residualRefreshInterval_{50}; //!< 残差刷新周期。
    };

    /**
     * @class emberfield::KrylovSmoother
     * @brief 用现有 Krylov 实现从当前近似解执行有界平滑。
     * @details 通过恒等预条件执行基础迭代。达到预算时保留最后近似解，
     * 崩溃或出现非有限数时抛出异常并保留外部初值。CG 要求对称正定矩阵。
     * 根据右端产生的迭代系数通常使该动作非线性。若用于 AMG，外层方法须允许组合后的动作。
     * @tparam T 实数精度。
     * @tparam I CSR 索引。
     * @tparam Options 选择 CG 或 BiCGStab 的平滑参数类型。
     * @par 使用示例
     * @code{.cpp}
     * emberfield::CgSmrOptions<double> options;
     * options.maxIterations_ = 3;
     * emberfield::CgSmoother<double> smoother(options);
     * smoother.setup(matrix);
     * smoother.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I, class Options>
        requires std::same_as<Options, CgSmrOptions<T>> || std::same_as<Options, BiCgStabSmrOptions<T>>
    class KrylovSmoother final : public Smoother<T, I> {
        static constexpr bool conjugateGradient = std::same_as<Options, CgSmrOptions<T>>;
        using Resources =
            std::conditional_t<conjugateGradient, iteration::CgResources<T, I>, iteration::BiCgStabResources<T, I>>;
        using EngineOptions = std::conditional_t<conjugateGradient, PcgSolverOptions<T>, BiCgStabSolverOptions<T>>;

    public:
        /** @brief 构造执行器。 @param[in] options 迭代预算、绝对容差和刷新周期。 */
        explicit KrylovSmoother(Options options = {}) : options_(options) {
            if (options.maxIterations_ < 0 || options.residualRefreshInterval_ < 1 ||
                !std::isfinite(options.absoluteTolerance_) || options.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid Krylov smoothing options");
            }
        }

        /** @brief 准备矩阵和 Krylov 工作区。 @param[in] matrix 本阶段的矩阵。 */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            state_ = std::make_unique<Resources>(matrix);
        }

        /*!
         * @brief 从 x 开始执行有界迭代并写回近似解。
         * @param[in] rhs 右端项。
         * @param[in,out] x 当前近似解。
         * @throws std::runtime_error 迭代崩溃或出现非有限数。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            if (!state_) {
                throw std::logic_error("Krylov smoother requires setup");
            }
            auto& state = *state_;
            iteration::validateVectors(state.x_.size(), state.x_.deviceId(), rhs, x);
            state.rhs_.copyDataFrom(rhs);
            state.x_.copyDataFrom(x);
            auto operations = state.context_.operations();
            auto observe = [](const IterationInfo<T>&) noexcept {};
            IdentityAction identity;
            const EngineOptions parameters{options_.maxIterations_, T(0), options_.absoluteTolerance_,
                                           options_.residualRefreshInterval_};
            SolveResult<T> result;
            if constexpr (conjugateGradient) {
                result = algorithms::cg(parameters, operations, identity, state.workspace(), observe);
            }
            else {
                result = algorithms::biCgStab(parameters, operations, identity, state.workspace(), observe);
            }
            if (result.status_ != SolveStatus::Converged && result.status_ != SolveStatus::MaxIterations) {
                throw std::runtime_error("Krylov smoothing failed");
            }
            x.copyDataFrom(state.x_);
        }

    private:
        struct IdentityAction {
            void apply(const Vector<T>& source, Vector<T>& target) { target.copyDataFrom(source); }
        };

        Options options_; //!< 平滑预算及真实残差配置。
        std::unique_ptr<Resources> state_; //!< 与求解器共用表示的独占矩阵计划和向量。
    };

    template <linalg::Scalar T, CsrIndex I = int>
    using CgSmoother = KrylovSmoother<T, I, CgSmrOptions<T>>;

    template <linalg::Scalar T, CsrIndex I = int>
    using BiCgStabSmoother = KrylovSmoother<T, I, BiCgStabSmrOptions<T>>;
} // namespace emberfield
