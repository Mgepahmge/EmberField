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
     * @brief 用部分主元 LU 原位分解主机粗层矩阵。
     *
     * @details
     * 先把 CSR
     * 条目累加到行主序矩阵，同一行的重复列仍计入系数。以矩阵最大绝对值作为主元的参考尺度，每一步交换最大主元所在行并执行消元，
     * 将下三角倍乘系数写在对角线下方。
     *
     * 输入数值需要有限且主元相对于参考尺度充分大。分解为 O(n³) 时间和 O(n²) 因子存储，适宜由调用方限制阶数的小粗层。
     * 异常时不得用本次部分写入的因子求解。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @tparam I 有符号 CSR 行偏移和列索引类型，满足 CsrIndex。
     * @param[in] n 正的粗矩阵阶数。
     * @param[in] offsets 长度 n+1 的合法 CSR 行偏移。
     * @param[in] columns 每一项对应的合法列。
     * @param[in] values 与列数组一一对应的系数。
     * @param[in,out] lu 进入前置零、长度 n*n 的行主序存储。
     * @param[out] pivots 接收 n 次逐步行交换位置。
     * @pre CSR 索引可读，且各数组在输入和输出之间不交叠。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 参考尺度无效、主元数值奇异或因子出现非有限值。
     *
     * @code{.cpp}
     * factorCoarseLu<double, int>(n, offsets, columns, values, lu, pivots);
     * @endcode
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
     * @brief 对主机右端应用已分解粗矩阵的 LU。
     *
     * @details
     * 先按逐次主元交换重排右端，再以单位对角的 L 前代，最后用 U 回代。rhs
     * 在求解过程中同时保存排列后的右端、中间解和最终解，因子与主元表仅被读取。
     *
     * 计算量为 O(n²)，不需要另分配长度 n 的工作数组。可在同一因子上处理多个独立右端，调用方决定结果如何写回设备。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in] n 与分解一致的矩阵阶数。
     * @param[in] lu 已通过检查的行主序 LU 因子。
     * @param[in] pivots 分解生成的逐步行交换表。
     * @param[in,out] rhs 长度 n 的输入右端，退出时保存解。
     * @pre 因子与主元来自同一次成功的 factorCoarseLu，且 rhs 不与其共享存储。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * solveCoarseLu<double>(n, lu, pivots, rhs);
     * @endcode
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
