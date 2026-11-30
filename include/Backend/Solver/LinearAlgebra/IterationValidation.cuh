/**
 * @file include/Backend/Solver/LinearAlgebra/IterationValidation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中检查迭代线性代数的矩阵和向量边界。
 *
 * @details 此处检查非空方阵，以及右端项、解和准备状态之间的尺寸和设备对应关系。Backend
 * 的求解器、平滑器和预条件器共用这些入口。
 *
 * 数值有限性、对称正定性及别名限制依具体操作检查或由调用方保证。
 */
/**
 * @namespace emberfield::iteration
 * @brief 检查迭代求解所需的矩阵、尺寸和设备前置条件。
 */

#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/LinearAlgebra/Operations.cuh>
namespace emberfield {
    /**
     * @brief 提供求解组件共享的矩阵和向量前置条件检查。
     */
    namespace iteration {
        /*!
         * @brief 检查非空方阵。
         * @tparam T 精度。
         * @tparam I 索引。
         * @param[in] matrix 输入。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * validateMatrix(matrix);
         * @endcode
         */
        template <linalg::Scalar T, CsrIndex I>
        void validateMatrix(const CsrMatrix<T, I>& matrix) {
            if (!matrix.rowCount() || matrix.rowCount() != matrix.columnCount()) {
                throw std::invalid_argument("Solver requires a nonempty square matrix");
            }
        }
        /*!
         * @brief 检查向量尺寸与设备。
         * @tparam T 精度。
         * @param[in] n 维度。
         * @param[in] device 所属设备。
         * @param[in] rhs 右端项。
         * @param[in] x 解。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * validateVectors(n, device, rhs, x);
         * @endcode
         */
        template <linalg::Scalar T>
        void validateVectors(std::size_t n, int device, const Vector<T>& rhs, const Vector<T>& x) {
            if (rhs.size() != n || x.size() != n) {
                throw std::invalid_argument("Solver vector shape mismatch");
            }
            linalg::detail::commonDevice({device, rhs.deviceId(), x.deviceId()});
        }
    } // namespace iteration
} // namespace emberfield
