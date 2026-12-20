/**
 * @file src/Core/Algorithms/FEM/SymbolicAssembly.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 符号计数、规范坐标和显式工作区上的连通分量算法。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#include <Core/Algorithms/FEM/SymbolicAssembly.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace emberfield::algorithms::fem {
    using assembly::Index;

    AssemblyCounts countAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                                 assembly::AssemblyLimits limits) {
        if (!n || !limits.maxDofs_ || !limits.maxStencils_ || !limits.maxLocalEntries_ || !limits.maxNonzeros_) {
            throw std::invalid_argument("组装维度和预算必须为正");
        }
        if (n > limits.maxDofs_ || stencils.size() > limits.maxStencils_ || !std::in_range<Index>(n) ||
            n == std::numeric_limits<std::size_t>::max() || n > limits.maxNonzeros_) {
            throw std::length_error("符号组装维度或模板超限");
        }
        std::size_t entries = 0, locals = 0;
        for (const auto& row : stencils) {
            if (row.empty()) {
                throw std::invalid_argument("局部模板不得为空");
            }
            if (row.size() > limits.maxLocalEntries_ / row.size() ||
                row.size() * row.size() > limits.maxLocalEntries_ - entries) {
                throw std::length_error("局部矩阵展开超限");
            }
            entries += row.size() * row.size();
            if (row.size() > std::numeric_limits<std::size_t>::max() - locals) {
                throw std::length_error("局部向量展开溢出");
            }
            locals += row.size();
            for (std::size_t a = 0; a < row.size(); ++a) {
                if (row[a] >= n) {
                    throw std::out_of_range("局部DOF超出全局空间");
                }
            }
        }
        if (entries > std::numeric_limits<std::size_t>::max() - n ||
            entries + n > std::numeric_limits<std::size_t>::max() / sizeof(std::pair<Index, Index>)) {
            throw std::length_error("符号候选字节数溢出");
        }
        return {entries, locals};
    }

    void validateStencilUniqueness(std::span<const assembly::DofList> stencils, std::span<std::uint64_t> scratch) {
        for (const auto& row : stencils) {
            auto sorted = scratch.first(row.size());
            std::copy(row.begin(), row.end(), sorted.begin());
            std::sort(sorted.begin(), sorted.end());
            if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                throw std::invalid_argument("同一局部模板重复DOF");
            }
        }
    }

    /*!
     * @brief 枚举全局矩阵的对角和局部模板贡献，并生成排序去重的坐标前缀。
     *
     * @details 先补齐 n 个对角坐标，再对每个模板生成局部自由度的有序笛卡尔积。
     * 全局按行、列排序后压缩重复坐标。使用返回长度截取有效前缀。
     *
     * @param[in] n 全局自由度数。
     * @param[in] stencils 已验证的局部自由度模板。
     * @param[out] coordinates 容纳 n 加上各模板长度平方之和的工作区。
     * @pre 模板编号均合法，工作区长度与枚举条数相等。
     * @return 去重后的坐标数。
     * @code{.cpp}
     * const auto nnz = assemblyCoordinates(n, stencils, coordinates);
     * const auto unique = coordinates.first(nnz);
     * @endcode
     */
    std::size_t assemblyCoordinates(std::size_t n, std::span<const assembly::DofList> stencils,
                                    std::span<std::pair<Index, Index>> coordinates) {
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < n; ++i) {
            coordinates[cursor++] = {static_cast<Index>(i), static_cast<Index>(i)};
        }
        for (const auto& row : stencils) {
            for (auto a : row) {
                for (auto b : row) {
                    coordinates[cursor++] = {static_cast<Index>(a), static_cast<Index>(b)};
                }
            }
        }
        EMBERFIELD_NVTX_SCOPE("emberfield::assembly::buildAssemblyPlan/sortUnique");
        std::sort(coordinates.begin(), coordinates.end());
        return static_cast<std::size_t>(std::unique(coordinates.begin(), coordinates.end()) - coordinates.begin());
    }

    /*!
     * @brief 从规范坐标填充全局 CSR、局部条目映射和自由度连通分量。
     *
     * @details 对每行统计坐标数并求前缀和，生成 CSR 行偏移。随后按模板顺序
     * 二分查找每个局部条目的全局列位置，同时合并在同一模板中出现的自由度。
     * 最后将并查集根整理为连续的连通分量编号。
     *
     * @param[in] n 全局自由度数。
     * @param[in] stencils 生成规范坐标时使用的同一组有序模板。
     * @param[in] coordinates 排序去重后的有效坐标前缀。
     * @param[out] o 借用的 CSR、槽映射、偏移及并查集输出数组。
     * @pre 坐标包含全部对角及局部条目，各输出容量按 n、模板数量和局部条目数预先分配。
     * @return 连通分量数量。
     */
    std::size_t fillAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                             std::span<const std::pair<Index, Index>> coordinates, AssemblyOutput o) {
        std::fill(o.offsets_.begin(), o.offsets_.end(), 0);
        std::size_t next = 0;
        for (auto [r, c] : coordinates) {
            ++o.offsets_[static_cast<std::size_t>(r) + 1];
            o.columns_[next++] = c;
        }
        std::partial_sum(o.offsets_.begin(), o.offsets_.end(), o.offsets_.begin());
        std::iota(o.parent_.begin(), o.parent_.end(), 0);
        const auto root = [&](std::size_t i) {
            while (o.parent_[i] != i) {
                o.parent_[i] = o.parent_[o.parent_[i]];
                i = o.parent_[i];
            }
            return i;
        };
        std::size_t matrixCursor = 0, vectorCursor = 0, rowIndex = 0;
        o.matrixOffsets_[0] = 0;
        o.vectorOffsets_[0] = 0;
        for (const auto& row : stencils) {
            for (auto a : row) {
                const auto ra = root(static_cast<std::size_t>(a)), rb = root(static_cast<std::size_t>(row[0]));
                o.parent_[std::max(ra, rb)] = std::min(ra, rb);
                auto begin = o.columns_.begin() + o.offsets_[a], end = o.columns_.begin() + o.offsets_[a + 1];
                for (auto b : row) {
                    o.slots_[matrixCursor++] = std::lower_bound(begin, end, static_cast<Index>(b)) - o.columns_.begin();
                }
            }
            ++rowIndex;
            vectorCursor += row.size();
            o.matrixOffsets_[rowIndex] = matrixCursor;
            o.vectorOffsets_[rowIndex] = vectorCursor;
        }
        std::fill(o.labels_.begin(), o.labels_.end(), std::numeric_limits<std::size_t>::max());
        std::size_t componentCount = 0;
        for (std::size_t i = 0; i < n; ++i) {
            auto rootIndex = root(i);
            if (o.labels_[rootIndex] == std::numeric_limits<std::size_t>::max()) {
                o.labels_[rootIndex] = componentCount++;
            }
            o.components_[i] = o.labels_[rootIndex];
        }
        return componentCount;
    }
} // namespace emberfield::algorithms::fem
