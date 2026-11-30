/**
 * @file include/Core/Algorithms/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计数、枚举并归并活动单元的局部侧。
 *
 * @details
 * 以规范节点身份和节点数比较侧，保留原母元和局部侧编号。调用者先按规模分配记录及不支持项，随后归并得到带相邻使用列表的侧。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <array>
namespace emberfield::algorithms::mesh {
    using namespace emberfield::mesh;
    /**
     * @struct emberfield::algorithms::mesh::FacetRecord
     * @brief 一个局部侧的有界节点及来源。
     * @code
     * FacetRecord record{};
     * @endcode
     */
    struct FacetRecord {
        std::array<Index, 4> nodes_{}; //!< 排序节点，只有前size项有效。
        std::size_t size_{}; //!< 节点数。
        FacetUse use_; //!< 母单元侧身份。
        std::size_t ordinal_{}; //!< 输入遍历序，用于稳定关联顺序。
    };
    /**
     * @struct emberfield::algorithms::mesh::FacetCounts
     * @brief 后端分配规模。
     * @code
     * auto counts=countFacets(mesh,active,limit);
     * @endcode
     */
    struct FacetCounts {
        std::size_t visits_{}, //!< 枚举的侧访问次数。
            unsupported_{}; //!< 遇到的未知单元数。
    };
    /*!
     * @brief 查询侧记录容量并验证引用与预算。
     * @param[in] mesh 不可变网格。
     * @param[in] active 活动域。
     * @param[in] limit 正侧访问预算。
     * @pre 输入生命周期覆盖调用。
     * @return 精确记录数量；引用越界、预算超限抛标准异常。
     * @code
     * auto counts=countFacets(mesh,active,limit);
     * @endcode
     */
    FacetCounts countFacets(const Mesh& mesh, std::span<const CellRef> active, std::size_t limit);
    /*!
     * @brief 枚举并按节点身份与输入序排序，原位写入结果及单元检查scratch。
     * @param[in] mesh 网格。
     * @param[in] active 活动域。
     * @param[in] records 精确容量侧输出。
     * @param[in] unsupported 精确容量未知单元输出。
     * @param[in] cells 与active等长的可写scratch。
     * @pre countFacets成功，输出不交叠；不并发修改输入。
     * @note 无；重复活动单元抛invalid_argument。
     * @code
     * enumerateFacets(mesh,active,records,unsupported,cells);
     * @endcode
     */
    void enumerateFacets(const Mesh& mesh, std::span<const CellRef> active, std::span<FacetRecord> records,
                         std::span<CellRef> unsupported, std::span<CellRef> cells);
    /*!
     * @brief 比较两个记录的节点键。
     * @param[in] a 记录。
     * @param[in] b 记录。
     * @pre size不超过4。
     * @return 节点键是否相同。
     * @code
     * if(sameFacet(a,b)) {}
     * @endcode
     */
    bool sameFacet(const FacetRecord& a, const FacetRecord& b);

    /*!
     * @brief 按相同节点身份归并连续局部侧记录。
     *
     * @details
     * 沿排序后的数组扫描每段相同的侧标识，将其中的母元及局部侧使用按原记录顺序写入同一拓扑侧。第一个记录提供该侧的节点身份。
     *
     * 一个使用对应外侧，两个使用可供后续比较邻接几何，其余情况保留给调用方诊断。已有 facets
     * 元素保留，本次只追加分组结果。
     * @param[in] records 由枚举阶段生成并按同一侧身份排列的局部侧记录。
     * @param[in,out] facets 接收追加拓扑侧的数组。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * groupFacets(records, facets);
     * @endcode
     */
    void groupFacets(std::span<const FacetRecord> records, std::vector<emberfield::mesh::Facet>& facets);
} // namespace emberfield::algorithms::mesh
