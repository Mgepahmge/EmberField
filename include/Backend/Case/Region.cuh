/**
 * @file include/Backend/Case/Region.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立网格物理组索引并求值算例区域选择器。
 *
 * @details
 * 成员索引按维数和标签区分物理组，块显式分类覆盖实体继承。选择器按标签或唯一同维名称查找成员，并组合有界的并集、交集和差集。
 *
 * Core 构建成员索引并求值选择树。Backend 封装诊断预算、结果所有权和最终空选的业务诊断，
 * 供算例绑定解释未知名称和维数错配。调用方可以为同一不可变网格复用物理组索引。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Mesh/PhysicalMembership.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::RegionResult
     * @brief 选择结果与诊断，不把错误当成合法空集合。
     * @code{.cpp}
     * auto r = resolveRegion(selector, index);
     * @endcode
     */
    struct RegionResult {
        std::vector<mesh::CellRef> cells_; //!< 去重排序结果。
        Diagnostics diagnostics_; //!< 未知组、名称歧义、空结果或限额错误。
    };
    /*!
     * @brief 为Mesh建立有效物理分组索引。
     *
     * @details
     * 对物理组建立按维度和整数标签查询的成员索引，并登记可用的组名。对于单元块，显式物理标签优先；缺少显式标签时使用所属几何实体的标签。
     *
     * 索引保持单元的网格块及行身份，使后续区域选择可在不扫描整个网格的情况下执行。限额约束索引构建中访问的记录；预算不足时无法返回部分索引。
     *
     * @throws std::invalid_argument 访问限额为零。
     * @throws std::length_error 索引构建超出访问限额。
     *
     * @param[in] mesh 已验证网格。
     * @param[in] maxEntries 最大单元访问数和分组成员数。
     * @pre maxEntries为正。
     * @return 拥有的索引，不借用网格。
     * @see emberfield::algorithms::mesh::indexPhysicalGroups
     * @code{.cpp}
     * auto index = buildPhysicalMembership(mesh);
     * @endcode
     */
    [[nodiscard]] PhysicalMembership buildPhysicalMembership(const mesh::Mesh& mesh, std::size_t maxEntries = 1000000);
    /*!
     * @brief 解析物理组与并交差集合，可独立于算例绑定使用。
     *
     * @details
     * 从选择树的物理组叶节点取得成员，再执行并集、交集或差集。查询按维度解释名称或标签；对集合分支检查维度相容，并限制递归深度和处理的成员数量。
     *
     * 结果带有单元选择和诊断。调用者应先检查诊断再消费成员，缺失组、非法选择器或最终空集通过诊断报告。资源限额本身非法时立即抛出异常。
     *
     * @throws std::invalid_argument 资源限额包含零值。
     *
     * @param[in] selector 选择表达式。
     * @param[in] index 有效分组索引。
     * @param[in] limits 深度、对象和结果记录上限。
     * @pre 限额为正；索引成员有序且去重。
     * @return 解析结果；空最终结果报告EMPTY_SELECTION，不静默选择全域。
     * @note 不判断外边界、材料或活动域。标准分配异常向上传递。
     * @code{.cpp}
     * const auto index = buildPhysicalMembership(mesh);
     * const auto result = resolveRegion(selector, index);
     * if (!result.diagnostics_.hasErrors()) {
     *     const auto& cells = result.cells_;
     *     // 在同一网格中用 cells 建立后续绑定。
     * }
     * @endcode
     */
    [[nodiscard]] RegionResult resolveRegion(const RegionSelector& selector, const PhysicalMembership& index,
                                             CaseLimits limits = {});
} // namespace emberfield::problem
