/**
 * @file include/Backend/Solver/Smoother/Identity.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供保留输入近似解的恒等平滑器。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>

namespace emberfield {
    /**
     * @class emberfield::IdentitySmoother
     * @brief 验证准备状态和向量之后保留近似解。
     * @details 适用于需要已有平滑组件、但该阶段保持原值的组合。组件只持有矩阵的形状和设备标识。
     * @tparam T 实数精度。
     * @tparam I CSR 索引类型。
     * @par 使用示例
     * @code{.cpp}
     * emberfield::IdentitySmoother<double> smoother;
     * smoother.setup(matrix);
     * smoother.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IdentitySmoother final : public Smoother<T, I> {
    public:
        /** @brief 记录非空方阵的向量维度和设备。 @param[in] matrix 本阶段的矩阵。 */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            size_ = matrix.rowCount();
            device_ = matrix.rowOffsets().deviceId();
        }

        /*!
         * @brief 保持传入的近似解。
         * @param[in] rhs 右端项，仅验证形状和设备。
         * @param[in,out] x 当前近似解，内容保留。
         * @throws std::logic_error 尚未准备。
         * @throws std::invalid_argument 矩阵与向量不匹配。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            if (!size_) {
                throw std::logic_error("Identity smoother requires setup");
            }
            iteration::validateVectors(size_, device_, rhs, x);
        }

    private:
        std::size_t size_{}; //!< 向量维度，零表示未准备。
        int device_{}; //!< 系数矩阵所在设备。
    };
} // namespace emberfield
