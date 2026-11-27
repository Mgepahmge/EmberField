/**
 * @file include/Backend/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 拥有侧拓扑构建的存储与预算入口。
 *
 * @details 将网格数据转换为后续有限元流程可使用的拓扑表示。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
namespace emberfield::mesh {
    /*!
     * @brief 为完整一阶常见单元建立活动域侧关联。
     * @param[in] mesh 借用不可变网格。
     * @param[in] active 唯一有效单元引用。
     * @param[in] maxFacets 最大局部侧访问数，防止中间表无限增长。
     * @pre maxFacets为正；active不含重复；无几何质量前提。
     * @return 独立结果；支持Triangle3、Quad4、Tet4、Hex8、Prism6和Pyramid5。
     * @throws std::invalid_argument 重复单元或零限额；out_of_range引用越界；length_error超过限额。
     * @note 不检查Jacobian，不从坐标合并节点，不提供外法向。
     * @code
     * auto t=buildFacetTopology(mesh,active);
     * @endcode
     */
    [[nodiscard]] FacetTopology buildFacetTopology(const Mesh& mesh, std::span<const CellRef> active,
                                                   std::size_t maxFacets = 10000000);
} // namespace emberfield::mesh
