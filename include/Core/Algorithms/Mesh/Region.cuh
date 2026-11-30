/**
 * @file include/Core/Algorithms/Mesh/Region.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构建物理组索引并执行有界区域集合选择。
 *
 * @details 该算法层只处理网格成员关系和选择树，不保存算例会话状态。索引构建阶段
 * 解析显式标签和实体继承关系。选择阶段递归执行并集、交集和差集，并把未知组、维数
 * 不匹配及资源超限写入调用方提供的诊断对象。最终空选由 Backend 按算例语义报告。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Mesh/PhysicalMembership.cuh>

namespace emberfield::algorithms::mesh {
    /**
     * @brief 建立物理组到网格单元的稳定索引。
     *
     * @details 显式单元标签优先于分类实体继承标签。逐块、逐行追加单元引用，直接维持网格块及行号顺序。
     * 成员唯一性依赖输入网格已校验的物理标签，同一块中的同一标签只访问一次。名称索引保留同维度下的多标签情况，交给选择阶段报告歧义。
     * @param[in] mesh 已验证的网格，只在调用期间借用。
     * @param[in] maxEntries 物理组、单元访问和成员追加共用的记录上限。
     * @return 独立拥有的物理归属索引。
     * @throws std::invalid_argument 上限为零。
     * @throws std::length_error 建立索引会超过上限。
     * @pre 网格拓扑和分类引用已经通过 IO 或 Backend 校验。
     *
     * @code{.cpp}
     * const auto index = indexPhysicalGroups(mesh, 1000000);
     * @endcode
     */
    problem::PhysicalMembership indexPhysicalGroups(const emberfield::mesh::Mesh& mesh, std::size_t maxEntries);

    /**
     * @brief 求值物理组选择树并返回排序后的单元引用。
     *
     * @details 物理组叶节点通过标签或唯一名称取得成员，集合节点按维数一致性执行并、交、差。
     * 每次访问检查选择深度与记录限额。集合合并前核对两侧维数及候选规模。选择错误写入诊断，
     * 可能伴随部分结果，调用方必须先验收诊断再使用返回成员。最终空集的业务语义由上层决定。
     * @param[in] selector 选择树。
     * @param[in] index 与 selector 同一网格生成的物理归属索引。
     * @param[in] limits 选择深度、访问记录、中间结果和诊断上限。
     * @param[in,out] diagnostics 追加选择失败及资源限制信息。
     * @return 拥有的排序、去重单元引用。
     * @pre limits 的各项上限为正，index 中的成员已经排序去重。
     *
     * @code{.cpp}
     * problem::Diagnostics diagnostics(limits.maxDiagnostics_);
     * const auto cells = selectRegion(selector, index, limits, diagnostics);
     * if (!diagnostics.hasErrors()) {
     *     // 只有无错误时才把 cells 交给绑定流程。
     * }
     * @endcode
     */
    std::vector<emberfield::mesh::CellRef> selectRegion(const problem::RegionSelector& selector,
                                                        const problem::PhysicalMembership& index,
                                                        const problem::CaseLimits& limits,
                                                        problem::Diagnostics& diagnostics);
} // namespace emberfield::algorithms::mesh
