/**
 * @file include/Backend/Case/Region.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从网格构建物理组索引并求值算例区域。
 *
 * @details
 * 同一索引可服务同一网格上的多个选择器，例如活动域、材料和边界。标签与名称均在指定维数内查找，结果使用原网格块和块内行索引。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Mesh/PhysicalMembership.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::RegionResult
     * @brief 保存按网格块和块内行排序的成员以及解析诊断。
     *
     * @details
     * 解析有错误时，已返回的成员可能只来自部分分支。使用成员前检查 diagnostics_。
     *
     * 成员值是零基的块索引和块内行。需要原网格标签时，在同一 Mesh
     * 的对应元素块读取标签数组。成功结果可直接用于活动单元序列或后续物理条件关联。
     */
    struct RegionResult {
        std::vector<mesh::CellRef> cells_; //!< 去重排序结果。
        Diagnostics diagnostics_; //!< 未知组、名称歧义、空结果或限额错误。
    };

    /*!
     * @brief 为网格建立按维数和标签定位的物理组成员索引。
     *
     * @details
     * 先登记组声明和非空名称，再遍历单元块。块指定物理标签时采用块值，显式空列表也覆盖实体标签。块未指定时查找分类实体并继承其物理标签，实体索引包含分区实体。已声明但无成员的组仍有索引条目。
     *
     * 同维同名的各个标签均保留，供求值时判定歧义。每个成员保存块索引和块内行。组声明数、单元访问数和成员写入共用
     * maxEntries，进入多个组的单元按写入次数计数。
     *
     * @par 名称与成员的来源
     *
     * 名称仅由物理组声明登记。单元块的实际标签可为此前未声明的组建立成员条目，此类组可按维数和标签查询。空名称不进入名称索引。索引按值保存组键和成员引用，重复查询可以复用；若更换网格或块的分类关系，应重新索引。
     *
     * @param[in] mesh 已验证的原网格。
     * @param[in] maxEntries 声明、访问和成员写入的合计上限。
     * @return 独立拥有名称及成员表的索引。成员编号在原网格中解释。
     * @throws std::invalid_argument maxEntries 为零。
     * @throws std::length_error 建表超出预算。
     */
    [[nodiscard]] PhysicalMembership buildPhysicalMembership(const mesh::Mesh& mesh, std::size_t maxEntries = 1000000);
    /*!
     * @brief 将物理组选择树求值为同维单元集合。
     *
     * @details
     * 叶节点以维数及正整数标签或非空名称定位物理组。名称须在该维数内唯一。组不存在、名称歧义和表达式非法时将位置写入诊断。
     *
     * 组合节点对有序成员执行并集、交集或差集。参与组合的分支须同维，差集以两个操作数按左减右求值。每次请求独立检查深度、访问节点数、名称字节数和集合规模。无其他错误且最终为空时添加
     * EMPTY_SELECTION。
     *
     * @par 规模检查与错误定位
     *
     * 根节点计为第 1
     * 层。查询叶节点时检查成员长度，合并前还检查两个候选集合的总规模，因此差集或交集的最终输出很短时，中间输入也可能触发预算。嵌套操作数的诊断路径包含
     * operands 的位置，便于定位未知或歧义的叶节点。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::problem::RegionResult selectMeshRegion(
     *     const emberfield::mesh::Mesh& mesh,
     *     const emberfield::problem::RegionSelector& selector,
     *     const emberfield::problem::CaseLimits& limits) {
     *         const auto membership = emberfield::problem::buildPhysicalMembership(mesh, limits.maxValues_);
     *     return emberfield::problem::resolveRegion(selector, membership, limits);
     * }
     * @endcode
     *
     * @param[in] selector 待求值的选择树。
     * @param[in] index 成员已排序且去重的物理组索引。
     * @param[in] limits 选择树、名称、记录与诊断限额。
     * @return 选择成员及诊断。先核对 diagnostics_.hasErrors() 再消费成员。
     * @throws std::invalid_argument 任一资源上限为零。
     */
    [[nodiscard]] RegionResult resolveRegion(const RegionSelector& selector, const PhysicalMembership& index,
                                             CaseLimits limits = {});
} // namespace emberfield::problem
