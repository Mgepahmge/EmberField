/** @file FacetTopology.cuh @brief 在借用工作区中枚举、排序活动单元侧。 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <array>
namespace emberfield::algorithms::mesh {
    using namespace emberfield::mesh;
    /** @brief 一个局部侧的有界节点及来源。@code FacetRecord record{}; @endcode */
    struct FacetRecord {
        std::array<Index, 4> nodes_{}; ///< 排序节点，只有前size项有效。
        std::size_t size_{}; ///< 节点数。
        FacetUse use_; ///< 母单元侧身份。
        std::size_t ordinal_{}; ///< 输入遍历序，用于稳定关联顺序。
    };
    /** @brief 后端分配规模。@code auto counts=countFacets(mesh,active,limit); @endcode */
    struct FacetCounts {
        std::size_t visits_{}, unsupported_{}; ///< 侧访问及未知单元数。
    };
    /** @brief 查询侧记录容量并验证引用与预算。
     * @param mesh 不可变网格。@param active 活动域。@param limit 正侧访问预算。
     * @pre 输入生命周期覆盖调用。@return 精确记录数量；引用越界、预算超限抛标准异常。
     * @code auto counts=countFacets(mesh,active,limit); @endcode */
    FacetCounts countFacets(const Mesh& mesh, std::span<const CellRef> active, std::size_t limit);
    /** @brief 枚举并按节点身份与输入序排序，原位写入结果及单元检查scratch。
     * @param mesh 网格。@param active 活动域。@param records 精确容量侧输出。
     * @param unsupported 精确容量未知单元输出。@param cells 与active等长的可写scratch。
     * @pre countFacets成功，输出不交叠；不并发修改输入。@note 无；重复活动单元抛invalid_argument。
     * @code enumerateFacets(mesh,active,records,unsupported,cells); @endcode */
    void enumerateFacets(const Mesh& mesh, std::span<const CellRef> active, std::span<FacetRecord> records,
                         std::span<CellRef> unsupported, std::span<CellRef> cells);
    /** @brief 比较两个记录的节点键。@param a 记录。@param b 记录。@pre size不超过4。
     * @return 节点键是否相同。@code if(sameFacet(a,b)) {} @endcode */
    bool sameFacet(const FacetRecord& a, const FacetRecord& b);
} // namespace emberfield::algorithms::mesh
