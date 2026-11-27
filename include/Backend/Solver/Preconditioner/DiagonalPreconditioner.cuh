/** @file DiagonalPreconditioner.cuh @brief 设备正对角Jacobi预条件动作，区别于多轮Jacobi平滑器。 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/LocalBlockExecution.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>

namespace emberfield {
    /** @brief 从正对角构造固定SPD缩放，apply覆盖输出且允许别名。
     * @tparam T 精度。@tparam I 索引。@details setup失败保留旧状态，来源随后可销毁。
     * 不认证完整矩阵SPD，同实例不可并发。@code DiagonalPreconditioner<double> p;p.setup(a);p.apply(r,z); @endcode */
    template <linalg::Scalar T, CsrIndex I = int>
    class DiagonalPreconditioner final : public Preconditioner<T, I> {
    public:
        /** @brief 创建空状态，无参数无额外约束。@note 无返回值。@code DiagonalPreconditioner<double> p; @endcode */
        DiagonalPreconditioner() = default;
        /** @brief RAII释放，无参数无额外约束。@note 无返回值。@code { DiagonalPreconditioner<double> p; } @endcode */
        ~DiagonalPreconditioner() override = default;
        DiagonalPreconditioner(const DiagonalPreconditioner&) = delete; ///< 独占可变缓存。
        DiagonalPreconditioner& operator=(const DiagonalPreconditioner&) = delete; ///< 禁止复制。
        /** @brief 转移缓存。@param other 来源随后未就绪。@pre 无并发。@note 无返回值。
         * @code auto q=std::move(p); @endcode */
        DiagonalPreconditioner(DiagonalPreconditioner&& other) noexcept = default;
        /** @brief 转移赋值。@param other 来源。@pre 无并发。@return 当前对象。@code q=std::move(p); @endcode */
        DiagonalPreconditioner& operator=(DiagonalPreconditioner&& other) noexcept = default;
        /** @brief 在设备提取正有限对角及有限倒数。@param matrix 非空有限方阵。
         * @pre 规范化后对角严格正。@note 无返回值。@throws std::invalid_argument 条件不满足。
         * @code p.setup(a); @endcode */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::DiagonalPreconditioner::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto frozen = linalg::detail::freezeCanonical(matrix);
            auto next = std::make_unique<State>(matrix.rowCount(), matrix.rowOffsets().deviceId());
            const auto& a = frozen.matrix();
            preconditioner::detail::positiveDiagonal(a.rowCount(), a.rowOffsets().deviceData(),
                                                     a.columnIndices().deviceData(), a.deviceValues(), sizeof(I) == 8,
                                                     next->inverse_.deviceData(), next->status_.deviceData());
            state_ = std::move(next);
        }
        /** @brief 计算z=D^-1*rhs，保留输出地址与策略。@param rhs 有限输入。@param x 覆盖输出。
         * @pre setup成功，尺寸设备匹配。@note 无返回值。@throws std::logic_error 未setup。
         * @throws std::runtime_error 非有限结果。@code p.apply(r,z); @endcode */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::DiagonalPreconditioner::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Diagonal preconditioner requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.inverse_.size(), s.device_, rhs, x);
            linalg::detail::OperationScope scope(s.device_);
            s.rhs_.copyDataFrom(rhs);
            preconditioner::detail::applyDiagonal(s.inverse_.size(), s.inverse_.deviceData(), s.rhs_.deviceData(),
                                                  s.result_.deviceData(), s.status_.deviceData());
            x.copyDataFrom(s.result_);
        }

    private:
        /** @brief 拥有逆对角及复用缓存。@code State s(n,device); @endcode */
        struct State {
            Vector<T> inverse_, rhs_, result_; ///< 逆对角、输入快照与事务输出。
            CudaBuffer<int> status_; ///< 单元素校验状态。
            int device_; ///< 所属设备。
            /** @brief 分配状态。@param n 长度。@param device 所属设备。@pre 当前设备一致。
             * @note 无返回值。@code State s(n,device); @endcode */
            State(std::size_t n, int device) : inverse_(n), rhs_(n), result_(n), status_(1), device_(device) {}
        };
        std::unique_ptr<State> state_; ///< 最近成功状态，空为未就绪。
    };
} // namespace emberfield
