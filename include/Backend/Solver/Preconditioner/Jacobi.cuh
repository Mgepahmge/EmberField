/**
 * @file include/Backend/Solver/Preconditioner/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造从零初值执行的 Jacobi 预条件动作。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Smoother/Jacobi.cuh>

namespace emberfield {
    /**
     * @class emberfield::JacobiPreconditioner
     * @brief 以固定次数的 Jacobi 平滑从零初值计算校正量。
     * @details 每次调用清空独立的校正向量，再将平滑结果复制到输出。使用单次单位权重
     * 平滑时等价于对角近似逆。选择 PCG 时，调用者负责验证组合满足对称正定条件。
     * @tparam T 标量精度。
     * @tparam I CSR 索引。
     * @par 使用示例
     * @code{.cpp}
     * emberfield::JacobiSmrOptions<double> smoothing{1, 1.0};
     * emberfield::JacobiPreconditioner<double> preconditioner(smoothing);
     * preconditioner.setup(matrix);
     * preconditioner.apply(residual, correction);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class JacobiPreconditioner final : public Preconditioner<T, I> {
    public:
        /** @brief 接收独立的平滑配置。 @param[in] smoothing 固定次数和权重。 */
        explicit JacobiPreconditioner(JacobiSmrOptions<T> smoothing = {1, T(1)}) : smoothing_(smoothing) {
            const Jacobi<T, I> validated(smoothing);
        }

        /*!
         * @brief 用矩阵建立平滑器和独立校正向量。
         * @param[in] matrix 满足 Jacobi 平滑要求的非空方阵。
         * @note 准备失败保留上一成功状态。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix.rowCount(), smoothing_);
            next->smoother_.setup(matrix);
            state_ = std::move(next);
        }

        /*!
         * @brief 从零计算校正，保留目标存储并允许输入输出别名。
         * @param[in] rhs 残差输入。
         * @param[out] x 输出校正量。
         * @throws std::logic_error 未准备。
         * @throws std::invalid_argument 向量与矩阵维数或设备不匹配。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            if (!state_) {
                throw std::logic_error("Jacobi preconditioner requires setup");
            }
            auto& state = *state_;
            iteration::validateVectors(state.correction_.size(), state.correction_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(state.correction_.deviceId());
            linalg::detail::zero(state.correction_.deviceData(), state.correction_.size());
            state.smoother_.apply(rhs, state.correction_);
            x.copyDataFrom(state.correction_);
        }

    private:
        struct State {
            Jacobi<T, I> smoother_; //!< 已准备的平滑器。
            Vector<T> correction_; //!< 每次调用从零开始的工作向量。
            State(std::size_t size, JacobiSmrOptions<T> smoothing) : smoother_(smoothing), correction_(size) {}
        };

        JacobiSmrOptions<T> smoothing_; //!< 平滑器配置。
        std::unique_ptr<State> state_; //!< 最近成功准备的状态。
    };
} // namespace emberfield
