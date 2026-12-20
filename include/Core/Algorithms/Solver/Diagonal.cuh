/**
 * @file include/Core/Algorithms/Solver/Diagonal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算 CSR 各行对角项的倒数。
 *
 * @details
 * 按行累加重复对角系数，检查对角是否非零且有限，并检查倒数能否在当前精度下表示。输出为独立的全局设备向量，等待后续平滑或预条件使用。
 */
#pragma once
#include <Core/DataStructure/Execution/BufferTransfers.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>

namespace emberfield::linalg {
    /*!
     * @brief 在主机逐行计算逆对角，并在矩阵设备上返回独立向量。
     *
     * @details 在矩阵所属设备建立作用域，复制行偏移、列号和系数到主机。
     * 逐行按输入顺序累加所有对角条目，再检查对角及倒数是否有限、对角是否非零。
     * 例如同一行的对角贡献 2 与 3 对应倒数 1/5，正负贡献相消为零时拒绝。
     * 有限负对角允许通过。对角以外的数值不参加本检查。
     * 设矩阵有 N 行、M 个存储条目，扫描与主机暂存规模均为 O(N+M)。
     * 结果上传后，离开作用域恢复调用前的设备。
     *
     * @tparam T 系数和倒数使用的实数精度。
     * @tparam I CSR 结构索引类型。
     * @param[in] matrix 只读的有效 CSR 方阵。
     * @pre 调用方已同步矩阵的外部写入。
     * @return 长度等于矩阵行数的全局设备向量。其存储独立于 matrix。
     * @throws std::invalid_argument 矩阵为空或不是方阵，或对角缺失、为零、非有限或倒数非有限。
     * @throws CudaError 设备切换、数据传输或设备分配失败。
     *
     * @code{.cpp}
     * const auto inverse = inverseDiagonal(matrix);
     * // inverse 可借给针对 matrix 准备的 Jacobi 运算。
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    Vector<T> inverseDiagonal(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::inverseDiagonal", emberfield::NvtxColor::Cyan);
        if (!matrix.rowCount() || matrix.rowCount() != matrix.columnCount()) {
            throw std::invalid_argument("Inverse diagonal requires a nonempty square matrix");
        }
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        const auto offsets = detail::hostCopy(matrix.rowOffsets());
        const auto columns = detail::hostCopy(matrix.columnIndices());
        const auto values = detail::hostCopy(matrix.values());
        std::vector<T> inverse(matrix.rowCount());
        for (std::size_t row = 0; row < matrix.rowCount(); ++row) {
            T diagonal{};
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j) {
                if (columns[j] == static_cast<I>(row)) {
                    diagonal += values[j];
                }
            }
            if (!std::isfinite(diagonal) || diagonal == 0 || !std::isfinite(T(1) / diagonal)) {
                throw std::invalid_argument("Missing or invalid diagonal");
            }
            inverse[row] = T(1) / diagonal;
        }
        return Vector<T>{std::span<const T>(inverse)};
    }
} // namespace emberfield::linalg
