/**
 * @file include/Backend/Solver/Smoother/BlockRelaxationSmoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从传入初值作固定全局残差校正的局部块平滑器。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#pragma once
#include <Backend/Solver/Preconditioner/BlockRelaxation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>

namespace emberfield {
    /**
     * @brief 组合局部预条件动作与完整A残差，不清零传入初值。
     * @tparam T 标量。
     * @tparam I 索引。
     * @details 每外扫描x+=damping*B*(rhs-A*x)。
     * 固定次数/参数不保证收敛或整个AMG周期SPD；setup失败保留旧状态；实例不可并发。
     * @code
     * BlockRelaxationSmoother<double> s(options,2,1.0);s.setup(a);s.apply(b,x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockRelaxationSmoother final : public Smoother<T, I> {
    public:
        /*!
         * @brief 固定局部动作和外扫描数。
         * @param[in] options 局部配置。
         * @param[in] outerSweeps 全局残差刷新次数。
         * @param[in] damping 校正缩放，正有限。
         * @pre 外扫描正，配置合法。
         * @note 无返回值。
         * @code
         * BlockRelaxationSmoother<double> s(options,1,1.0);
         * @endcode
         */
        explicit BlockRelaxationSmoother(BlockRelaxationOptions<T> options = {}, int outerSweeps = 1, T damping = 1) :
            options_(std::move(options)), outerSweeps_(outerSweeps), damping_(damping) {
            if (outerSweeps < 1 || !std::isfinite(damping) || damping <= 0) {
                throw std::invalid_argument("Invalid block smoother options");
            }
            BlockRelaxation<T, I> validate(options_);
        }
        /*!
         * @brief 建立独立状态，失败保留旧状态。
         * @param[in] matrix 有限非空方阵。
         * @pre 满足局部动作条件。
         * @note 无返回值。
         * @code
         * s.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxationSmoother::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix, options_);
            state_ = std::move(next);
        }
        /*!
         * @brief 保留初值进行外扫描，支持别名与全部存储策略。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出解。
         * @pre setup成功，尺寸设备匹配，输入有限。
         * @note 无返回值。
         * @throws std::logic_error 未setup。
         * @throws std::runtime_error 非有限结果。
         * @code
         * s.apply(b,x);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxationSmoother::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Block smoother requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(s.x_.deviceId());
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            for (int k = 0; k < outerSweeps_; ++k) {
                s.context_.residual(s.rhs_, s.x_, s.residual_);
                s.local_.apply(s.residual_, s.correction_);
                s.context_.axpy(damping_, s.correction_, s.x_);
            }
            if (!linalg::detail::finiteValues(s.x_.size(), s.x_.deviceData())) {
                throw std::runtime_error("Nonfinite block smoother result");
            }
            x.copyDataFrom(s.x_);
        }

    private:
        /**
         * @struct emberfield::BlockRelaxationSmoother::State
         * @brief 独占局部动作、完整残差上下文和缓存。
         * @code
         * State s(a,o);
         * @endcode
         */
        struct State {
            BlockRelaxation<T, I> local_; //!< 局部近似逆，与完整残差上下文共享只读快照。
            linalg::IterationContext<T, I> context_; //!< 完整A残差上下文，共享同一已发布快照。
            Vector<T> rhs_, //!< 右端项快照。
                x_, //!< 当前近似解。
                residual_, //!< 当前残差。
                correction_; //!< 局部块产生的校正。
            /*!
             * @brief 构建候选。
             * @param[in] a 输入。
             * @param[in] o 配置。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code
             * State s(a,o);
             * @endcode
             */
            State(const CsrMatrix<T, I>& a, const BlockRelaxationOptions<T>& o) :
                State(linalg::detail::freezeCanonical(a), o) {}
            /*!
             * @brief 共享一次规范化的快照。
             * @param[in] a 快照。
             * @param[in] o 固定配置。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code
             * State s(frozen,o);
             * @endcode
             */
            State(linalg::detail::CanonicalCsrSnapshot<T, I> a, const BlockRelaxationOptions<T>& o) :
                local_(o), context_(a), rhs_(a.matrix().rowCount()), x_(a.matrix().rowCount()),
                residual_(a.matrix().rowCount()), correction_(a.matrix().rowCount()) {
                local_.setupSnapshot(std::move(a));
            }
        };
        BlockRelaxationOptions<T> options_; //!< 固定局部配置。
        int outerSweeps_; //!< 固定全局残差校正次数。
        T damping_; //!< 固定正缩放。
        std::unique_ptr<State> state_; //!< 最近成功状态。
    };
} // namespace emberfield
