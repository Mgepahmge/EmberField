/**
 * @file include/Core/Algorithms/FEM/VertexNumbering.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用排序scratch建立确定性顶点DOF编号。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <algorithm>
#include <cstdint>
namespace emberfield::algorithms::fem {
    /*!
     * @brief 复制节点身份后原位排序去重。
     * @param[in] vertices 局部节点序列。
     * @param[in] unique 与输入等长的可写scratch。
     * @pre 输入合法，区域不交叠。
     * @return 唯一节点前缀长度，不分配数组。
     * @code
     * auto count=uniqueVertices(vertices,scratch);
     * @endcode
     */
    inline std::size_t uniqueVertices(std::span<const mesh::Index> vertices, std::span<mesh::Index> unique) {
        std::copy(vertices.begin(), vertices.end(), unique.begin());
        std::sort(unique.begin(), unique.end());
        return static_cast<std::size_t>(std::unique(unique.begin(), unique.end()) - unique.begin());
    }
    /*!
     * @brief 在已排序唯一节点表中建立每个局部节点的全局DOF。
     * @param[in] vertices 原局部节点序列。
     * @param[in] unique 唯一有序节点表。
     * @param[in] dofs 与vertices等长的可写结果。
     * @pre unique由同一vertices构建，编号可由uint64表示，输出不与输入交叠。
     * @note 无返回值；不分配数组。
     * @code
     * numberVertices(vertices,unique,dofs);
     * @endcode
     */
    inline void numberVertices(std::span<const mesh::Index> vertices, std::span<const mesh::Index> unique,
                               std::span<std::uint64_t> dofs) {
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            dofs[i] = static_cast<std::uint64_t>(std::lower_bound(unique.begin(), unique.end(), vertices[i]) -
                                                 unique.begin());
        }
    }
} // namespace emberfield::algorithms::fem
