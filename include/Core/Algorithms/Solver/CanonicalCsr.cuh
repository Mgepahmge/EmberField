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
     * @brief 规范化 CSR 并转换索引，主机排序及合并重复项后上传。
     *
     * @details
     * 首先检查行列维度和非零槽位数能否由目标索引表示。相同的受支持索引类型、设备可访问的输入且通过有序唯一性检查时，直接在设备上复制索引与数值。
     *
     * 其余路径将三个数组复制到主机，逐行按列号稳定排序并累加同列项。稳定排序保留相同坐标各项的原输入顺序，显式零仍作为结构项保留。最后将规范结构和值构造成独立的全局设备矩阵。
     *
     * 返回对象独立拥有存储，可用来构造固定迭代快照。有限值检查由相应调用者执行，因为重复数值相加可能产生非有限结果。
     *
     * @throws std::length_error 行列维度或输入槽位数超出目标索引类型范围。
     *
     * @tparam Out 结果索引。
     * @tparam T 精度。
     * @tparam I 来源索引。
     * @param[in] matrix 输入。
     * @pre 所有尺寸均能由 Out 表示，当前设备正确。
     * @return 有序且无重复的 global CSR。
     * @code
     * auto input = canonical<int>(matrix);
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
