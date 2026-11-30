/**
 * @file include/Backend/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从活动单元集合构建可共享的侧拓扑。
 *
 * @details 入口按计数结果分配侧记录和未支持单元数组，借助 Core
 * 枚举、排序和归并同一侧的使用关系。拓扑以网格节点身份匹配，保留每侧的母元和局部侧编号。
 *
 * 几何及算例绑定可重用拓扑结果，以相邻活动单元数量区分外侧、内部侧和需要诊断的非流形侧。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
namespace emberfield::mesh {
    /*!
     * @brief 从指定活动单元构造侧身份和相邻使用关系。
     *
     * @details
     * 先按支持的单元族统计侧数、检查访问限额并分配临时记录，再枚举并按规范节点身份排序。相同节点集合归并为一侧，关联保留母元
     * CellRef 和母元局部侧号。
     *
     * 拓扑以节点身份判等，不因坐标重合合并。返回对象按关联数量区分外侧和共享侧；不支持的单元单独保留供调用方诊断。
     * @param[in] mesh 借用不可变网格。
     * @param[in] active 唯一有效单元引用。
     * @param[in] maxFacets 最大局部侧访问数，防止中间表无限增长。
     * @pre maxFacets为正；active不含重复；无几何质量前提。
     * @return 独立结果；支持Triangle3、Quad4、Tet4、Hex8、Prism6和Pyramid5。
     * @throws std::invalid_argument 重复单元或零限额；out_of_range引用越界；length_error超过限额。
     *
     * @code{.cpp}
     * const auto topology = buildFacetTopology(mesh, activeCells);
     * @endcode
     */
    [[nodiscard]] FacetTopology buildFacetTopology(const Mesh& mesh, std::span<const CellRef> active,
                                                   std::size_t maxFacets = 10000000);
} // namespace emberfield::mesh
