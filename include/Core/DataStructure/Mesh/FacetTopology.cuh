/**
 * @file include/Core/DataStructure/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义网格侧身份、母元使用和归并拓扑。
 *
 * @details 侧保存有序或规范的节点身份及从活动单元到局部侧的引用。使用方可根据关联数识别外侧、内侧和非流形情形。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <compare>

namespace emberfield::mesh {
    /**
     * @struct emberfield::mesh::CellRef
     * @brief 当前网格中的单元位置，与持久tag和未来DOF编号分离。
     * @code
     * CellRef cell{0,2};
     * @endcode
     */
    struct CellRef {
        Index block_{}; //!< 块索引。
        Index element_{}; //!< 块内单元索引。
        auto operator<=>(const CellRef&) const = default; //!< 按位置进行确定性比较。
    };
    /**
     * @struct emberfield::mesh::FacetUse
     * @brief 单元侧的拥有者及局部序号。
     * @code
     * FacetUse use{{0,2},1};
     * @endcode
     */
    struct FacetUse {
        CellRef cell_; //!< 拥有该侧的活动单元。
        Index localSide_{}; //!< 参考单元内的侧序号，不等于法向方向。
    };
    /**
     * @struct emberfield::mesh::Facet
     * @brief 按节点身份规范化的单元侧。
     * @code
     * bool exterior=facet.uses_.size()==1;
     * @endcode
     */
    struct Facet {
        std::vector<Index> nodes_; //!< 排序后的完整节点身份，只用于匹配，不用于积分。
        std::vector<FacetUse> uses_; //!< 1为外侧，2为内部侧，大于2为非流形。
    };
    /**
     * @struct emberfield::mesh::FacetTopology
     * @brief 余维一拓扑的构建结果；未知布局不自动降阶。
     * @code
     * auto topology=buildFacetTopology(mesh,active);
     * @endcode
     */
    struct FacetTopology {
        std::vector<Facet> facets_; //!< 已识别的侧，确定性排序。
        std::vector<CellRef> unsupported_; //!< 无可靠侧目录的单元；非空时不能判定全域外边界。
    };
} // namespace emberfield::mesh
