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
     * @brief 复制节点身份后原位排序去重。
     * @param[in] vertices 局部节点序列。
     * @param[in] unique 与输入等长的可写scratch。
     * @pre 输入合法，区域不交叠。
     * @return 唯一节点前缀长度，不分配数组。
     * @code
     * auto count=uniqueVertices(vertices,scratch);
     * @endcode
     */
    inline std::size_t uniqueVertices(std::span<const emberfield::mesh::Index> vertices,
                                      std::span<emberfield::mesh::Index> unique) {
        std::copy(vertices.begin(), vertices.end(), unique.begin());
        std::sort(unique.begin(), unique.end());
        return static_cast<std::size_t>(std::unique(unique.begin(), unique.end()) - unique.begin());
    }
    /*!
     * @brief 在已排序唯一节点表中建立每个局部节点的全局DOF。
     * @param[in] vertices 原局部节点序列。
     * @param[in] unique 唯一有序节点表。
     * @param[in] dofs 与vertices等长的可写结果。
     * @pre unique由同一vertices构建，编号可由uint64表示，输出不与输入交叠。
     * @note 无返回值；不分配数组。
     * @code
     * numberVertices(vertices,unique,dofs);
     * @endcode
     */
    inline void numberVertices(std::span<const emberfield::mesh::Index> vertices,
                               std::span<const emberfield::mesh::Index> unique, std::span<std::uint64_t> dofs) {
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            dofs[i] = static_cast<std::uint64_t>(std::lower_bound(unique.begin(), unique.end(), vertices[i]) -
                                                 unique.begin());
        }
    }

    using CellConnectivities = std::set<std::pair<emberfield::mesh::CellFamily, std::vector<emberfield::mesh::Index>>>;

    struct ConnectivityCheck {
        std::optional<std::size_t> repeatedNode_;
        bool duplicateCell_{};
    };

    /*!
     * @brief 检查局部连接的节点重复及等价活动单元。
     *
     * @details
     * 复制并排序节点身份来构造规范键。出现重复时，根据最先出现在排序数组里的重复身份回查它在原局部数组的位置；此时 seen
     * 不增加记录。节点均不重复时， 以单元族和有序节点集合识别等价连接。
     *
     * 此检查使用网格节点身份，不按坐标吸附。原局部排列保留给需要有向几何和基函数的步骤；seen
     * 在一次空间准备期间可跨所有活动单元复用。
     * @param[in] family 候选参考几何族。
     * @param[in] nodes 母元局部顺序下的网格节点身份。
     * @param[in,out] seen 本次空间构造已经接受的规范连接集合。
     * @return 包含重复节点位置或重复连接标志；两个信号均为空或假时记录了新连接。
     *
     * @code{.cpp}
     * const auto check = recordConnectivity(family, nodes, seen);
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
     * 依序给每个输入 CellRef 记录其位置，再按引用键排序，供 lower_bound
     * 查询。排序移动的是查找条目，实际活动单元和与其对齐的积分、 材料行仍保持原顺序。
     *
     * 调用路径已对重复活动单元做诊断。该函数负责重建映射，复用 lookup 已有容量；对 m 个引用的排序耗时 O(m log m)。
     * @param[in] cells 活动单元的原行顺序。
     * @param[out] lookup 清空后写入按 CellRef 排序的键与原行号。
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
