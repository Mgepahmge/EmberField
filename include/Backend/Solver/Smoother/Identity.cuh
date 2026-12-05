/**
 * @file include/Backend/Solver/Smoother/Identity.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供保留当前近似解的恒等平滑器。
 *
 * @details IdentitySmoother 记录矩阵阶数和设备，并在每次应用时检查向量兼容性。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>

namespace emberfield {
    /**
     * @class emberfield::IdentitySmoother
     * @brief 验证调用契约后保留传入的近似解。
     *
     * @details 实例只保存非空方阵的阶数和设备，成功准备后可释放原矩阵。
     * 重新准备失败时保留旧记录。应用只检查元数据，向量可以引用同一对象。
     * 适合显式保留近似解的阶段，也可和会更新近似解的组件通过同一接口接入。
     * 同一实例上的准备和应用须串行。
     *
     * @tparam T 向量的实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 调用方已提供有效矩阵、同设备的右端及初始化过的近似解。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/Identity.cuh>
     *
     * void keepApproximation(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::IdentitySmoother<double> stage;
     *     stage.setup(matrix);
     *     stage.apply(rhs, x);
     *     // 下一阶段可继续使用当前近似解。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IdentitySmoother final : public Smoother<T, I> {
    public:
        /**
         * @brief 为给定 CSR 方阵建立平滑状态。
         *
         * @details 校验非空方阵，随后保存阶数和设备。校验异常发生在状态更新前。
         *
         * @param[in] matrix 用于准备的 CSR 方阵。
         * @pre 调用方已经完成矩阵的外部写入，同一实例正处于空闲状态。
         * @throws std::invalid_argument 矩阵为空或行列数不同。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            size_ = matrix.rowCount();
            device_ = matrix.rowOffsets().deviceId();
        }

        /*!
         * @brief 验证准备状态及向量兼容性并保留 x。
         *
         * @details 只读取尺寸和设备，允许输入输出为同一向量。
         *
         * @param[in] rhs 用于验证的右端项。
         * @param[in,out] x 当前近似解，内容及分配原样保留。
         * @throws std::logic_error 尚未完成准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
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
