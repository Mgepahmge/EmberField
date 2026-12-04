/**
 * @file include/Core/Algorithms/Solver/CoarseLu.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行主机端小矩阵部分主元 LU 与三角求解。
 *
 * @details 从 CSR 累加行主序矩阵并按最大幅值选择行主元，在既有存储中建立
 * LU。求解分别应用逐步主元交换、单位下三角前代和上三角回代。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace emberfield::algorithms::solver {
    /*!
     * @brief 将主机 CSR 粗层矩阵转换为带部分主元的紧凑 LU 因子。
     *
     * @details
     * 首先遍历各行，将 CSR 系数累加到预先清零的 n×n
     * 行主序数组。重复列的系数参与累加，因此得到与原稀疏矩阵对应的稠密表示。随后取稠密矩阵所有元素绝对值的最大值作为固定参考尺度。
     *
     * 从第 k 列开始，在 k 至 n-1
     * 行中选择绝对值最大的主元，记录行交换位置并交换完整稠密行。若主元绝对值与参考尺度之比不超过
     * std::numeric_limits<T>::epsilon()，则认为当前矩阵数值奇异。消元时将倍乘系数原位存入严格下三角部分，并更新右下方剩余子矩阵。最终数组的严格下三角表示单位下三角
     * L，对角线及上三角表示 U，主元表记录每一步的交换顺序。分解结束后检查全部因子是否有限。
     *
     * 稀疏转稠密的遍历成本为 O(nnz)，分解为 O(n³)，调用方需准备 O(n²) 因子存储和 O(n)
     * 主元存储。本入口面向主机端小规模粗层矩阵，可将成功得到的因子交给 solveCoarseLu 多次使用。
     *
     * @tparam T 实数标量类型。
     * @tparam I 满足 CsrIndex 的有符号索引类型。
     * @param[in] n 正的矩阵阶数。
     * @param[in] offsets 长度 n+1 的 CSR 行偏移。
     * @param[in] columns 每个非零条目的合法列下标。
     * @param[in] values 与 columns 对应的系数。
     * @param[in,out] lu 长度 n*n 且初始全部为零的行主序数组，退出时保存紧凑 LU 因子。
     * @param[out] pivots 长度 n 的逐步主元交换位置表。
     * @pre 输入 CSR 合法、数值有限，各数组有效且输入输出不交叠。
     * @throws std::invalid_argument 参考尺度为零或非有限、主元数值奇异、最终因子非有限。
     * @warning 异常发生时因子及主元可能已部分写入，须重新准备后才能再次分解。
     */
    template <linalg::Scalar T, CsrIndex I>
    void factorCoarseLu(std::size_t n, std::span<const I> offsets, std::span<const I> columns,
                        std::span<const T> values, std::span<T> lu, std::span<std::size_t> pivots) {
        T scale{};
        for (std::size_t row = 0; row < n; ++row) {
            for (auto j = offsets[row]; j < offsets[row + 1]; ++j) {
                lu[row * n + columns[j]] += values[j];
            }
        }
        for (T value : lu) {
            scale = std::max(scale, std::abs(value));
        }
        if (!std::isfinite(scale) || scale == 0) {
            throw std::invalid_argument("Singular AMG coarse matrix");
        }
        for (std::size_t k = 0; k < n; ++k) {
            std::size_t pivot = k;
            for (std::size_t row = k + 1; row < n; ++row) {
                if (std::abs(lu[row * n + k]) > std::abs(lu[pivot * n + k])) {
                    pivot = row;
                }
            }
            if (std::abs(lu[pivot * n + k]) / scale <= std::numeric_limits<T>::epsilon()) {
                throw std::invalid_argument("Singular or numerically singular AMG coarse matrix");
            }
            pivots[k] = pivot;
            if (pivot != k) {
                for (std::size_t j = 0; j < n; ++j) {
                    std::swap(lu[k * n + j], lu[pivot * n + j]);
                }
            }
            for (std::size_t row = k + 1; row < n; ++row) {
                lu[row * n + k] /= lu[k * n + k];
                for (std::size_t j = k + 1; j < n; ++j) {
                    lu[row * n + j] -= lu[row * n + k] * lu[k * n + j];
                }
            }
        }
        for (T value : lu) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Nonfinite coarse LU factors");
            }
        }
    }

    /*!
     * @brief 使用既有部分主元 LU 因子原位求解主机右端项。
     *
     * @details
     * 按分解时记录的先后顺序对 rhs 执行行交换，将原右端转换为排列后的向量。随后从首行向末行执行单位下三角 L
     * 的前代，在每一行减去已求得的前序分量贡献。最后从末行向首行执行 U 的回代，减去后续分量贡献并除以上三角对角系数。
     *
     * 整个过程在 rhs 内覆盖排列后的右端、中间解及最终解，无需额外分配向量。LU
     * 和主元表保持只读，可在同一矩阵的多个独立右端上复用。时间复杂度为 O(n²)，额外空间为 O(1)。
     *
     * @tparam T 实数标量类型。
     * @param[in] n 分解时使用的矩阵阶数。
     * @param[in] lu 长度 n*n 的紧凑行主序 LU 因子。
     * @param[in] pivots 长度 n 的逐步主元交换位置表。
     * @param[in,out] rhs 长度 n 的原始右端，退出时保存求得的解。
     * @pre 因子与主元表来自同一次成功的 factorCoarseLu，rhs 与两者不交叠。
     * @note 本入口直接执行三角求解，由调用方根据业务需要检查解的有限性和残差。
     */
    template <linalg::Scalar T>
    void solveCoarseLu(std::size_t n, std::span<const T> lu, std::span<const std::size_t> pivots, std::span<T> rhs) {
        for (std::size_t k = 0; k < n; ++k) {
            std::swap(rhs[k], rhs[pivots[k]]);
        }
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t j = 0; j < row; ++j) {
                rhs[row] -= lu[row * n + j] * rhs[j];
            }
        }
        for (std::size_t row = n; row-- > 0;) {
            for (std::size_t j = row + 1; j < n; ++j) {
                rhs[row] -= lu[row * n + j] * rhs[j];
            }
            rhs[row] /= lu[row * n + row];
        }
    }
} // namespace emberfield::algorithms::solver
