/**
 * @file include/Core/Algorithms/FEM/VertexNumbering.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 按网格节点身份构造一阶全局编号与活动单元查找表。
 *
 * @details 排序去重后用唯一节点表编号全部局部顶点。另提供局部连接签名判重和按 CellRef
 * 排序的活动行索引，供空间工厂保存并报告输入错误。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace emberfield::algorithms::fem {
    /*!
     * @brief 把局部顶点序列整理为升序的全局节点表。
     *
     * @details 复制原序列到调用方暂存，排序后将相同的节点身份合并成一个条目。
     * 返回有效前缀的长度，其余位置可作为暂存复用。同一网格节点无论在多少个局部连接中出现，
     * 都对应一个编号。编号取决于排序后的节点身份，与遍历单元的次序无关。
     * 对 m 个输入位置，比较排序的时间复杂度为 O(m log m)。
     *
     * @param[in] vertices 按活动单元局部顺序展平的网格节点索引。
     * @param[out] unique 与输入等长的宿主暂存。
     * @pre 两个跨度的存储不重叠。
     * @return 唯一节点数。空输入返回零。
     *
     * @code{.cpp}
     * std::vector<emberfield::mesh::Index> scratch(vertices.size());
     * const auto count = uniqueVertices(vertices, scratch);
     * const auto nodes = std::span(scratch).first(count);
     * std::vector<std::uint64_t> dofs(vertices.size());
     * numberVertices(vertices, nodes, dofs);
     * @endcode
     * @see emberfield::algorithms::fem::numberVertices
     */
    inline std::size_t uniqueVertices(std::span<const emberfield::mesh::Index> vertices,
                                      std::span<emberfield::mesh::Index> unique) {
        std::copy(vertices.begin(), vertices.end(), unique.begin());
        std::sort(unique.begin(), unique.end());
        return static_cast<std::size_t>(std::unique(unique.begin(), unique.end()) - unique.begin());
    }

    /*!
     * @brief 将每个局部顶点映射为全局自由度号。
     *
     * @details 对原序列的每个位置，在升序节点表中二分查找节点身份。
     * 节点在该表的零基位置就是全局编号。输出保留输入的局部顺序，同一节点在不同单元中得到相同编号。
     * 例如原序列 [7,2,7] 对应唯一表 [2,7] 和局部编号 [1,0,1]。
     * 设 m 为局部位置数，u 为唯一节点数，查询开销为 O(m log(u+1))。
     *
     * @param[in] vertices 原局部节点序列。
     * @param[in] unique 包含所有输入身份的升序唯一节点表。
     * @param[out] dofs 与 vertices 等长的全局自由度序列。
     * @pre 所有节点都在 unique 中，编号可由 uint64_t 表示，输出与输入存储独立。
     * @see emberfield::algorithms::fem::uniqueVertices
     */
    inline void numberVertices(std::span<const emberfield::mesh::Index> vertices,
                               std::span<const emberfield::mesh::Index> unique, std::span<std::uint64_t> dofs) {
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            dofs[i] = static_cast<std::uint64_t>(std::lower_bound(unique.begin(), unique.end(), vertices[i]) -
                                                 unique.begin());
        }
    }

    /// 按单元族和升序节点身份建立的规范连接集合。
    using CellConnectivities = std::set<std::pair<emberfield::mesh::CellFamily, std::vector<emberfield::mesh::Index>>>;

    /**
     * @struct emberfield::algorithms::fem::ConnectivityCheck
     * @brief 报告本次连接的局部节点重复或活动单元重复。
     *
     * @details 局部连接有重复节点时只设置 repeatedNode_。局部节点均唯一时才查询
     * 已登记的连接集合。两个字段分别为空和假时，本次连接已加入集合。
     * @see emberfield::algorithms::fem::recordConnectivity
     */
    struct ConnectivityCheck {
        std::optional<std::size_t> repeatedNode_; //!< 重复节点在原连接中首次出现的零基位置。
        bool duplicateCell_{}; //!< 本次规范连接已存在于集合中。
    };

    /*!
     * @brief 检查候选单元的局部顶点唯一性，并尝试登记规范连接。
     *
     * @details 复制并排序节点身份，查找相邻重复项。若存在重复，按排序序列选出编号最小的
     * 重复节点，返回它在原序列中的第一次出现位置，此时集合保持原状态。
     * 若节点均唯一，按单元族和有序节点集插入 seen。相同单元族的两种局部顶点排列
     * 会得到相同键。节点身份以网格索引为准，原局部序列可继续用于有向几何。
     *
     * @param[in] family 候选单元的参考几何族。
     * @param[in] nodes 母元局部顺序下有效的节点身份。
     * @param[in,out] seen 本次空间准备已接受的规范连接集合。
     * @return 局部重复位置或重复连接标志。两个信号均为空或假时已插入新连接。
     * @throws std::bad_alloc 分配临时节点表或集合条目失败。
     *
     * @code{.cpp}
     * const auto result = recordConnectivity(family, nodes, seen);
     * if (result.repeatedNode_) {
     *     const auto localIndex = *result.repeatedNode_;
     *     // 报告局部位置。
     * } else if (result.duplicateCell_) {
     *     // 报告与已有活动单元重复的连接。
     * }
     * @endcode
     */
    inline ConnectivityCheck recordConnectivity(emberfield::mesh::CellFamily family,
                                                std::span<const emberfield::mesh::Index> nodes,
                                                CellConnectivities& seen) {
        std::vector<emberfield::mesh::Index> sorted(nodes.begin(), nodes.end());
        std::sort(sorted.begin(), sorted.end());
        const auto repeated = std::adjacent_find(sorted.begin(), sorted.end());
        if (repeated != sorted.end()) {
            return {static_cast<std::size_t>(std::find(nodes.begin(), nodes.end(), *repeated) - nodes.begin()), false};
        }
        return {{}, !seen.emplace(family, std::move(sorted)).second};
    }

    /*!
     * @brief 建立从持久单元引用到活动行的查找表。
     *
     * @details
     * 依序给每个输入 CellRef 记录其零基原行号，再按引用键排序，供 lower_bound
     * 查询。排序移动的是查找条目，实际活动单元和与其对齐的积分、 材料行仍保持原顺序。
     *
     * 调用路径已对重复活动单元做诊断。该函数负责重建映射，复用 lookup 已有容量；对 m 个引用的排序耗时 O(m log m)。
     * @param[in] cells 活动单元的原行顺序。
     * @param[out] lookup 清空后写入按 CellRef 排序的键与原行号。
     * @pre 每个 CellRef 属于同一网格，活动行中的键唯一。
     * @throws std::bad_alloc 分配查找表失败，旧表已被清空。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * buildCellLookup(cells, lookup);
     * @endcode
     */
    inline void buildCellLookup(std::span<const emberfield::mesh::CellRef> cells,
                                std::vector<std::pair<emberfield::mesh::CellRef, std::size_t>>& lookup) {
        lookup.clear();
        lookup.reserve(cells.size());
        for (std::size_t row = 0; row < cells.size(); ++row) {
            lookup.emplace_back(cells[row], row);
        }
        std::sort(lookup.begin(), lookup.end());
    }
} // namespace emberfield::algorithms::fem
