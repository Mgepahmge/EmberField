/**
 * @file include/Backend/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从活动网格单元构建侧身份和母单元邻接关系。
 *
 * @details
 * Backend 按计数结果拥有临时记录、排序工作区和输出。Core
 * 按支持的元型枚举局部侧，并归并节点集合相同的记录。几何、有限元空间及热算例关联可据结果找到活动母侧。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>

namespace emberfield::mesh {
    /*!
     * @brief 按网格节点身份归并活动单元各侧并保存相邻使用关系。
     *
     * @details
     * 先验证正预算和活动引用并统计局部侧访问量。Triangle3、Quad4、Tet4、Hex8、Prism6 和 Pyramid5
     * 须为完整一阶布局才参与枚举。超出预算时在分配侧记录之前抛出异常。不支持的布局单独登记到
     * unsupported_，顺序与活动输入一致。
     *
     * @par 规范键和局部顺序
     * 通过单元连接关系把每个局部侧的节点转成全局连续节点索引，并将这些索引排序生成侧键。位置相同但身份不同的节点保留各自拓扑。相同侧键归并到一项，各项按键排序。每个侧的
     * uses_
     * 按原枚举顺序保存母单元引用和零基局部侧号，侧键序与母单元局部迹序可以不同。后续计算迹自由度或定向法向量时使用母单元和局部侧号。
     *
     * @par 活动边界和结果有效期
     * 仅有一个使用记录的侧是所选活动域的外侧，两条记录表示共享侧，超过两条时由上层决定如何处理非流形情况。若
     * unsupported_ 非空，邻接仅覆盖受支持单元，应先判断所需活动域是否完整。空活动范围返回空拓扑。结果拥有数组，CellRef
     * 与节点索引按原网格解释。
     *
     * @param[in] mesh 借用的网格，提供元素布局和连接关系。
     * @param[in] active 每个待处理单元的零基块索引与块内行，单元引用须唯一。
     * @param[in] maxFacets 受支持单元的局部侧访问总上限。共享侧按母侧使用次数计量。
     * @return 独立拥有的拓扑与未支持单元列表。
     * @throws std::invalid_argument 预算为零或活动单元引用重复。
     * @throws std::out_of_range 活动单元引用越界。
     * @throws std::length_error 访问总数超过预算。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <stdexcept>
     *
     * std::vector<emberfield::mesh::FacetUse> exteriorUses(
     *     const emberfield::mesh::Mesh& mesh,
     *     std::span<const emberfield::mesh::CellRef> active) {
     *     const auto topology = emberfield::mesh::buildFacetTopology(mesh, active);
     *     if (!topology.unsupported_.empty()) {
     *         throw std::invalid_argument("活动拓扑包含未支持的单元布局");
     *     }
     *
     *     std::vector<emberfield::mesh::FacetUse> exterior;
     *     for (const auto& facet : topology.facets_) {
     *         if (facet.uses_.size() == 1) {
     *             exterior.push_back(facet.uses_.front());
     *         }
     *     }
     *     return exterior;
     * }
     * @endcode
     */
    [[nodiscard]] FacetTopology buildFacetTopology(const Mesh& mesh, std::span<const CellRef> active,
                                                   std::size_t maxFacets = 10000000);
} // namespace emberfield::mesh
