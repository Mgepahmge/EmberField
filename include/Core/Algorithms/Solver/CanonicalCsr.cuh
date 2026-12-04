/**
 * @file include/Core/Algorithms/Solver/CanonicalCsr.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 规范化通用 CSR 并转换结构索引。
 *
 * @details 可直接使用的设备模式经校验后深复制。其余输入按行排序并合并同列项，再依据目标索引范围构造独立
 * CSR；排序保持同列项的原相对次序。
 */
#pragma once
#include <Core/DataStructure/Execution/BufferTransfers.cuh>
#include <Core/Operators/LibraryOperations.cuh>
#include <Core/Operators/Sparse/CsrFactory.cuh>
#include <algorithm>
#include <utility>

namespace emberfield::linalg::detail {
    /*!
     * @brief 把 CSR 行整理为升序唯一列，并转换到目标索引类型。
     *
     * @details 先检查行列维度和原始存储条目数能否由目标类型表示。
     * 当源与目标均为同一受支持的 int32 或 int64 类型，且输入可走设备检查时，
     * 每次验证列模式，已规范的输入直接复制各数组。通过模式检查只说明列结构可用于该路径。
     *
     * @par 主机规范化路径
     * 其余输入复制到主机。逐行收集列和值，按列稳定排序，再依输入相对次序累加重复列。
     * 例如一行的列 [2,0,2] 和系数 [5,4,-5] 整理为列 [0,2] 和系数 [4,0]。
     * 显式零保留在结构中，构造的新矩阵独立拥有数组。若某行含 k 个条目，该行主要开销为稳定排序和线性归并。
     * 数值累加采用 T，有限性由相应算法入口验证。
     *
     * @tparam Out 目标 CSR 索引类型。
     * @tparam T 系数精度。
     * @tparam I 输入 CSR 索引类型。
     * @param[in] matrix 借用的有效 CSR。
     * @pre 当前设备与矩阵运算要求一致，调用方已同步外部写入。
     * @return 列号升序且坐标唯一的独立 CSR，使用全局设备存储。默认空矩阵可返回默认构造的 CSR。
     * @throws std::length_error 行列维度或原始存储条目数超出目标索引范围。
     * @note 分配、传输和设备检查的异常向调用方传播。
     *
     * @code{.cpp}
     * const auto normalized = canonical<int>(matrix);
     * // normalized 持有独立数组，调用者可据此建立持久化矩阵快照。
     * @endcode
     */
    template <CsrIndex Out, Scalar T, CsrIndex I>
    CsrMatrix<T, Out> canonical(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::canonical", emberfield::NvtxColor::Cyan);
        if (!std::in_range<Out>(matrix.rowCount()) || !std::in_range<Out>(matrix.columnCount()) ||
            !std::in_range<Out>(matrix.nonZeroCount())) {
            throw std::length_error("Sparse operation exceeds its structural index range");
        }
        // 结构每次在设备重新检查；公开数值可写，不以地址缓存可信状态。
        if constexpr (std::same_as<Out, I> && (std::same_as<I, std::int32_t> || std::same_as<I, std::int64_t>)) {
            if (matrix.memoryType() != MemoryType::Pinned &&
                canonicalPattern(matrix.rowCount(), matrix.rowOffsets().deviceData(),
                                 matrix.columnIndices().deviceData())) {
                auto offsets = deviceCopy(matrix.rowOffsets());
                auto columns = deviceCopy(matrix.columnIndices());
                auto values = deviceCopy(matrix.values());
                if (matrix.rowCount() == 0 && offsets.empty()) {
                    return CsrMatrix<T, Out>{};
                }
                return emberfield::makeDeviceCsr(matrix.rowCount(), matrix.columnCount(), std::move(offsets),
                                                 std::move(columns), std::move(values));
            }
        }
        const auto offsets = hostCopy(matrix.rowOffsets());
        const auto columns = hostCopy(matrix.columnIndices());
        const auto values = hostCopy(matrix.values());
        std::vector<Out> outOffsets(matrix.rowCount() + 1, 0), outColumns;
        std::vector<T> outValues;
        for (std::size_t row = 0; row < matrix.rowCount(); ++row) {
            std::vector<std::pair<Out, T>> entries;
            for (auto index = offsets[row]; index < offsets[row + 1]; ++index) {
                const auto position = static_cast<std::size_t>(index);
                entries.emplace_back(static_cast<Out>(columns[position]), values[position]);
            }
            std::stable_sort(
                entries.begin(), entries.end(),
                [](const std::pair<Out, T>& left, const std::pair<Out, T>& right) { return left.first < right.first; });
            for (const auto& [column, value] : entries) {
                if (outColumns.size() > static_cast<std::size_t>(outOffsets[row]) && outColumns.back() == column) {
                    outValues.back() += value;
                }
                else {
                    outColumns.push_back(column);
                    outValues.push_back(value);
                }
            }
            outOffsets[row + 1] = static_cast<Out>(outValues.size());
        }
        return CsrMatrix<T, Out>(matrix.rowCount(), matrix.columnCount(), outOffsets, outColumns, outValues);
    }
} // namespace emberfield::linalg::detail
