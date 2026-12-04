/**
 * @file include/Core/Algorithms/Mesh/Region.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立物理组成员索引并计算区域选择表达式。
 *
 * @details 索引构建按单元块有效物理标签建立有序成员表，同时登记物理组名称。
 * 区域选择借用该索引，递归解析物理组及集合运算，将结果交给算例绑定和区域监测。
 * 同一网格可重复使用索引；选择过程独立记录访问预算和诊断。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Mesh/PhysicalMembership.cuh>

namespace emberfield::algorithms::mesh {
    /*!
     * @brief 建立物理组维数、标签、名称与网格单元引用之间的索引。
     *
     * @details 先登记普通实体与分区实体，以维数和实体标签为键，后登记的分区实体
     * 覆盖同键的普通实体。再登记物理组声明，为每组保留成员表，并将非空名称映射到
     * 同维度的标签集合。同维同名的多个标签都保留，以便后续识别名称歧义。
     *
     * @par 有效物理归属
     * 顺序遍历网格单元块。块显式提供的物理标签优先，包括显式空标签表。
     * 缺少显式标签时，查询块所属实体并继承其标签；没有匹配实体时该块无继承标签。
     * 对每个有效标签，使用块类型的维数和标签组成物理组键，逐一追加块内单元引用。
     * 因块号及块内单元号依次增长，成员天然有序。在已验证标签唯一的前提下，每组成员无重复。
     *
     * @par 计数与资源
     * 预算将每个物理组声明、每个遍历到的单元、每次组成员追加各计为一项。
     * 例如含三个单元、两个有效标签的块消耗三个单元访问项和六个成员项。
     * 实体查找表及名称集合另有存储开销。返回索引持有成员和名称数据，
     * 单元引用的解释仍依赖原网格的块和行身份。网格结构或物理归属变化后须重建索引。
     *
     * @param[in] mesh 已验证的只读网格，包含实体、物理组和单元块。
     * @param[in] maxEntries 声明、单元访问和成员追加共用的正计数上限。
     * @pre 网格引用有效，各块或继承实体的物理标签已经校验并去重。
     * @return 独立拥有成员表和名称索引的对象，组内引用按块号和块内行号排列。
     * @throws std::invalid_argument maxEntries 为零。
     * @throws std::length_error 构建过程超过计数上限。
     * @throws std::bad_alloc 索引或临时实体查找表分配失败。
     *
     * @see emberfield::algorithms::mesh::selectRegion
     */
    problem::PhysicalMembership indexPhysicalGroups(const emberfield::mesh::Mesh& mesh, std::size_t maxEntries);

    /*!
     * @brief 递归计算物理组选择树的并集、交集或差集。
     *
     * @details 根节点深度为一。每访问一个节点先检查递归深度和节点访问数。
     * 物理组叶节点必须指定 0 至 3 的维数及唯一一种身份，并且没有子节点。
     * 正标签直接查询成员表，名称先查同维名称索引，只有唯一标签时继续查询。
     * 叶节点结果为对应物理组有序成员的副本。
     *
     * @par 集合求值
     * 集合节点的 dimension_ 为 -1，且不带标签或名称。并集与交集至少含一个子节点，
     * 差集恰含两个子节点，按第一个集合减去第二个集合解释。先求首子树，
     * 再依次求剩余子树。每次合并先检查维数一致及两侧成员数之和不超过 maxValues_，
     * 然后使用有序集合运算构造结果。例如两个同维组的成员分别为
     * [(0,0),(0,2)] 与 [(0,1),(0,2)]，其交集为 [(0,2)]，差集为 [(0,0)]。
     * 对长度分别为 m 和 n 的有序输入，单次合并遍历 O(m+n) 个成员。
     *
     * @par 诊断与返回
     * 未知标签或名称记录 UNKNOWN_GROUP，同维名称歧义记录 AMBIGUOUS_GROUP，
     * 非法节点或维数不一致记录 INVALID_SELECTOR，深度、访问数或中间规模超限记录 RESOURCE_LIMIT。
     * 诊断路径从根的空路径开始，用 /operands/序号 指向子节点。
     * 子树失败可能返回空成员并继续参与上级运算，因此调用方应先检查诊断再消费成员。
     * 成功的空集合由上层按算例语义处理。诊断对象已有内容会保留。
     *
     * @param[in] selector 待求值的区域选择树。
     * @param[in] index 同一网格生成的成员和名称索引。
     * @param[in] limits 已验证的预算，控制最大深度、节点访问数、成员合并规模及名称长度。
     * @param[in,out] diagnostics 追加错误诊断的集合，由它自身的容量限制保存条数。
     * @pre 输入在调用期间保持有效，成员表按 CellRef 升序排列且无重复。
     * @return 独立拥有的排序去重单元引用序列，发生诊断时可能只是部分结果。
     * @throws std::bad_alloc 复制成员、分配集合结果或诊断失败。
     *
     * @par 使用示例
     * mesh 已验证，两个物理标签属于同一二维网格。调用方可反复使用 index 求其他区域。
     * @code{.cpp}
     * const problem::CaseLimits limits{};
     * const auto index = indexPhysicalGroups(mesh, limits.maxValues_);
     * problem::RegionSelector base;
     * base.dimension_ = 2;
     * base.tag_ = 11;
     * problem::RegionSelector remove;
     * remove.dimension_ = 2;
     * remove.tag_ = 12;
     * problem::RegionSelector selector;
     * selector.kind_ = problem::RegionKind::Difference;
     * selector.operands_ = {base, remove};
     * problem::Diagnostics diagnostics(limits.maxDiagnostics_);
     * const auto cells = selectRegion(selector, index, limits, diagnostics);
     * if (!diagnostics.hasErrors() && !cells.empty()) {
     *     // cells 可交给后续绑定或几何准备。
     * }
     * @endcode
     *
     * @see emberfield::algorithms::mesh::indexPhysicalGroups
     */
    std::vector<emberfield::mesh::CellRef> selectRegion(const problem::RegionSelector& selector,
                                                        const problem::PhysicalMembership& index,
                                                        const problem::CaseLimits& limits,
                                                        problem::Diagnostics& diagnostics);
} // namespace emberfield::algorithms::mesh
