/**
 * @file include/Backend/Solver/Iterative/Richardson.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供可组合预条件子的 Richardson 求解器。
 */
#pragma once
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Core/Algorithms/Solver/Richardson.cuh>

namespace emberfield {
    /**
     * @class emberfield::Richardson
     * @brief 用指定预条件器更新含初值的解向量。
     * @details setup 持有矩阵快照，准备预条件器和工作向量。校正采用固定外层权重，
     * 调用者根据矩阵和预条件动作选择能收敛的权重。同一实例可串行复用。
     * @tparam T 标量精度。
     * @tparam I CSR 索引类型。
     * @par 使用示例
     * @code{.cpp}
     * auto preconditioner = std::make_unique<emberfield::DiagonalPreconditioner<double>>();
     * emberfield::RichardsonSolverOptions<double> options;
     * options.omega_ = 0.75;
     * emberfield::Richardson<double> solver(options, std::move(preconditioner));
     * solver.setup(matrix);
     * const auto report = solver.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Richardson final : public Solver<T, I> {
    public:
        /*!
         * @brief 保存求解器配置和独占预条件子。
         * @param[in] options 外层迭代预算、松弛系数和容差。
         * @param[in] preconditioner 预条件子对象。空指针使用恒等动作。
         * @throws std::invalid_argument 预算为负、相对容差超出 [0, 1) 或其他数值配置不合法。
         */
        explicit Richardson(RichardsonSolverOptions<T> options = {},
                            std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            if (options.maxIterations_ < 0 || !std::isfinite(options.relativeTolerance_) ||
                options.relativeTolerance_ < 0 || options.relativeTolerance_ >= 1 ||
                !std::isfinite(options.absoluteTolerance_) || options.absoluteTolerance_ < 0 ||
                !std::isfinite(options.omega_) || options.omega_ <= 0) {
                throw std::invalid_argument("Invalid Richardson options");
            }
            if (!preconditioner_) {
                preconditioner_ = std::make_unique<Identity<T, I>>();
            }
        }

        /*!
         * @brief 建立迭代上下文，并用同一矩阵快照准备预条件子。
         * @param[in] matrix 有限非空方阵。
         * @pre 当前设备环境可进入矩阵所属设备。
         * @note 失败后须重新成功调用 setup。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Richardson::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }

        /*!
         * @brief 使用当前初值执行预条件 Richardson。
         * @param[in] rhs 右端项，可以与 x 别名。
         * @param[in,out] x 输入初值及输出解。
         * @return 求解状态、迭代次数及末次真实残差。
         * @throws std::logic_error 尚无可用准备状态。
         * @throws std::invalid_argument 输入形状或设备不匹配。
         */
        SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Richardson::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Richardson requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto ops = s.context_.operations();
            auto notify = [this](const IterationInfo<T>& info) noexcept { this->notifyIteration(info); };
            const auto result = algorithms::richardson(options_, ops, *preconditioner_, s.rhs_, s.x_, s.residual_,
                                                       s.correction_, notify);
            x.copyDataFrom(s.x_);
            return result;
        }

    private:
        struct State {
            linalg::IterationContext<T, I> context_; //!< 系数快照及设备运算资源。
            Vector<T> rhs_, x_, residual_, correction_; //!< 当前求解使用的独占工作向量。
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), residual_(matrix.rowCount()),
                correction_(matrix.rowCount()) {}
        };

        RichardsonSolverOptions<T> options_; //!< 固定外层迭代配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 独占预条件组件。
        std::unique_ptr<State> state_; //!< 最近成功准备的迭代状态。
    };
} // namespace emberfield
