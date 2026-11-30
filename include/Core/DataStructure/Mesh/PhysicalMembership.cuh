/**
 * @file include/Core/DataStructure/Mesh/PhysicalMembership.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 保存网格物理组到网格单元的索引表示。
 *
 * @details 索引把物理维数、标签和名称解析为稳定的单元引用序列。它只描述网格归属，
 * 供选择表达式求值、活动域裁剪和边界分类使用。构建算法按网格块及块内行号追加已验证标签的成员，
 * Backend 可在绑定和监测定位期间重复借用同一份索引。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <map>
#include <set>

namespace emberfield::problem {
    using GroupKey = std::pair<int, std::int64_t>; //!< 维数与物理标签，不是几何实体身份。
    /**
     * @struct emberfield::problem::PhysicalMembership
     * @brief 保存当前网格有效物理归属；支持无名组与块级空覆盖。
     *
     * @details members_ 以维数和物理标签为键，值是按网格块及块内行号排序的单元引用。
     * names_ 保存名称到标签集合的映射，因此同名组不会在索引层被静默合并。选择算法
     * 会在名称对应多个标签时生成歧义诊断。
     *
     * @par 使用示例
     * @code{.cpp}
     * const auto index = emberfield::algorithms::mesh::indexPhysicalGroups(mesh, 1000000);
     * const auto& members = index.members_.at({2, physicalTag});
     * // members 的引用只在 index 存活期间有效。
     * @endcode
     */
    struct PhysicalMembership {
        std::map<GroupKey, std::vector<mesh::CellRef>> members_; //!< 组到排序、去重单元表。
        std::map<std::pair<int, std::string>, std::set<std::int64_t>> names_; //!< 名字到标签集合，保留歧义。
    };
} // namespace emberfield::problem
