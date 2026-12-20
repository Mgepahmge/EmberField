/**
 * @file include/Core/DataStructure/Mesh/PhysicalMembership.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义物理组到单元位置的索引表示。
 *
 * @details 维度和物理标签用于查询成员，维度和名称用于查找候选标签。
 * 同一索引可供区域选择、活动域绑定和监测定位复用。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <map>
#include <set>

namespace emberfield::problem {
    using GroupKey = std::pair<int, std::int64_t>; //!< 物理组维度与标签。

    /**
     * @struct emberfield::problem::PhysicalMembership
     * @brief 保存当前网格中的有效物理归属及名称查找表。
     *
     * @details members_ 以维度和物理标签为键。声明过的物理组可对应空成员表，缺少名称的组仍可使用标签查询。
     * 构建时优先使用块级物理标签列表，显式空列表表示该块没有物理归属。缺省时尝试从分类实体继承，
     * 同键的分区实体优先于原始实体。成员按块及块内行号依次追加，来源重复声明标签时可产生重复引用。
     *
     * names_ 保存同维同名组的全部候选标签。按名称选择时，可区分名称不存在、唯一匹配和歧义。
     * 单元引用借助构建索引时的网格解释。改变物理归属或重新排列块和行后须重新构建。
     *
     * @par 使用示例
     * 示例调用 Core/Algorithms/Mesh/Region.cuh 中的索引构建函数，查询一个已知的二维组。
     * @code{.cpp}
     * std::size_t countSurfaceMembers(const emberfield::mesh::Mesh& mesh, std::int64_t physicalTag) {
     *     const auto index = emberfield::algorithms::mesh::indexPhysicalGroups(mesh, 1000000);
     *     const auto group = index.members_.find({2, physicalTag});
     *     if (group == index.members_.end()) {
     *         return 0;
     *     }
     *     return group->second.size();
     * }
     * @endcode
     */
    struct PhysicalMembership {
        std::map<GroupKey, std::vector<mesh::CellRef>> members_; //!< 按块和块内行号追加的成员记录。
        std::map<std::pair<int, std::string>, std::set<std::int64_t>> names_; //!< 同维同名的全部候选物理标签。
    };
} // namespace emberfield::problem
