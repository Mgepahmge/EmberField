/**
 * @file include/Core/DataStructure/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义活动单元到余维一侧的拓扑表示。
 *
 * @details 规范节点键标识可归并的侧，母元引用和局部侧号保留用于后续定位。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <compare>

namespace emberfield::mesh {
    /**
     * @struct emberfield::mesh::CellRef
     * @brief 以块索引和块内行号定位同一网格中的单元。按这两个字段依次比较。
     */
    struct CellRef {
        Index block_{}; //!< 块索引。
        Index element_{}; //!< 块内单元索引。
        auto operator<=>(const CellRef&) const = default; //!< 按位置进行确定性比较。
    };

    /**
     * @struct emberfield::mesh::FacetUse
     * @brief 记录一个活动单元对拓扑侧的使用，以及该侧在参考布局内的序号。
     */
    struct FacetUse {
        CellRef cell_; //!< 拥有该侧的活动单元。
        Index localSide_{}; //!< 参考单元布局中的局部侧序号。
    };

    /**
     * @struct emberfield::mesh::Facet
     * @brief 持有一条规范拓扑侧的节点键及所有已归并使用。
     *
     * @details 将局部侧的连续节点索引排序后作为匹配键，使不同母元的局部排列可以归并为同一侧。
     * 需要恢复参考侧节点顺序、法向或积分几何时，使用 FacetUse 中的母元及侧号回查原布局。
     */
    struct Facet {
        std::vector<Index> nodes_; //!< 升序排列的连续节点索引，作为侧匹配键。
        std::vector<FacetUse> uses_; //!< 受支持的活动单元对该侧的使用。
    };

    /**
     * @struct emberfield::mesh::FacetTopology
     * @brief 保存活动单元集合的余维一拓扑及其覆盖范围。
     *
     * @details 枚举阶段仅为具有受支持侧布局的活动单元产生记录。归并按规范节点键产生侧条目，
     * 每条使用记录保留母元和局部侧号。对拓扑完整的活动集合，一个使用表示外侧，
     * 两个使用表示内部邻接，更多使用表示非流形邻接。这里的外侧相对于本次选取的活动集合。
     *
     * @par 完整性与生命周期
     * unsupported_ 非空时，结果描述受支持单元的局部拓扑，一个已知使用不足以确认活动集合的外侧。
     * 该结构拥有结果数组，内部引用仍以构建时的网格和参考布局解释。网格中的节点或单元重新编号后应重建拓扑。
     *
     * @see emberfield::algorithms::mesh::groupFacets
     */
    struct FacetTopology {
        std::vector<Facet> facets_; //!< 按规范节点键排列的拓扑侧。
        std::vector<CellRef> unsupported_; //!< 缺少受支持侧布局的活动单元位置。
    };
} // namespace emberfield::mesh
