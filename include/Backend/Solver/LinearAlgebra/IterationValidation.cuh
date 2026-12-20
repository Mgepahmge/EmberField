/**
 * @file include/Backend/Solver/LinearAlgebra/IterationValidation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供迭代组件共用的形状与设备检查。
 *
 * @details 检查可在构造计划或改写输入之前执行。稀疏结构、系数与内存类型的检查由后续组件承担。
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
         * @brief 检查矩阵是否为非空方阵。
         * @tparam T 系数精度。
         * @tparam I CSR 索引类型。
         * @param[in] matrix 待验证的系数矩阵，只读取行列数。
         * @throws std::invalid_argument 行数为零或行列数不同。
         */
        template <linalg::Scalar T, CsrIndex I>
        void validateMatrix(const CsrMatrix<T, I>& matrix) {
            if (!matrix.rowCount() || matrix.rowCount() != matrix.columnCount()) {
                throw std::invalid_argument("Solver requires a nonempty square matrix");
            }
        }

        /*!
         * @brief 检查向量长度和 CUDA 设备是否与迭代状态匹配。
         * @details 两个向量长度均须等于 n。所有非负设备编号须一致，负编号表示未绑定设备。
         * @tparam T 向量精度。
         * @param[in] n 期望长度。
         * @param[in] device 已准备状态的设备编号，负值表示无设备约束。
         * @param[in] rhs 输入向量，只读取元数据。
         * @param[in] x 解向量，只读取元数据。
         * @throws std::invalid_argument 向量长度或非负设备编号不匹配。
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
