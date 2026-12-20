/**
 * @file include/Core/Algorithms/Mesh/FacetTopology.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计数、枚举并归并活动单元的局部侧。
 *
 * @details Core 将活动单元的侧拓扑构建分为计数、枚举排序和归并。调用方先按计数分配
 * 宿主暂存，再用同一份网格和活动单元序列填写局部侧记录。归并后的拓扑侧拥有节点表
 * 与母单元使用列表，可在释放暂存后继续用于边界识别和有限元几何计算。
 *
 * 侧身份由全局网格节点索引的有序序列确定。局部侧编号保留在母单元使用记录中，
 * 需要有向顶点、法向或侧测度时，由后续几何步骤依据该记录计算。
 *
 * @see emberfield::algorithms::mesh::countFacets
 * @see emberfield::algorithms::mesh::groupFacets
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <array>

namespace emberfield::algorithms::mesh {
    using namespace emberfield::mesh;

    /**
     * @struct emberfield::algorithms::mesh::FacetRecord
     * @brief 保存枚举阶段中一次母单元局部侧访问。
     *
     * @details nodes_ 的前 size_ 项是升序的网格节点索引，组成与节点数共同确定侧身份的键。
     * 例如相邻三角形分别以 [7, 4] 和 [4, 7] 访问同一条边，两条记录的键均为 [4, 7]。
     * use_ 仍保留各自的母单元和局部侧号。排序时，同键记录按 ordinal_ 排列，
     * 因而归并后仍能按活动单元遍历顺序读取邻接使用。
     *
     * @see emberfield::algorithms::mesh::enumerateFacets
     * @see emberfield::algorithms::mesh::sameFacet
     */
    struct FacetRecord {
        std::array<Index, 4> nodes_{}; //!< 升序网格节点索引，仅前 size_ 项参与比较。
        std::size_t size_{}; //!< 节点数。
        FacetUse use_; //!< 母单元侧身份。
        std::size_t ordinal_{}; //!< 输入遍历序，用于稳定关联顺序。
    };

    /**
     * @struct emberfield::algorithms::mesh::FacetCounts
     * @brief 描述为本次活动单元枚举精确分配的两种容量。
     *
     * @details visits_ 按母单元使用次数计算。相邻单元共享同一侧时，各自贡献一条记录。
     * unsupported_ 按未识别局部侧布局的活动单元计数，用于分配单独的诊断列表。
     *
     * @see emberfield::algorithms::mesh::countFacets
     */
    struct FacetCounts {
        std::size_t visits_{}, //!< 所有支持布局的局部侧访问总数。
            unsupported_{}; //!< 不支持局部侧布局的活动单元数。
    };

    /*!
     * @brief 检查活动单元引用并计算局部侧记录及不支持项的容量。
     *
     * @details 逐个访问活动单元的连接，按单元族、维数、阶次、节点数和参考布局选择侧模板。
     * 支持 complete 布局的一阶三角形、四边形、四面体、六面体、三棱柱和金字塔，
     * 单元分别贡献 3、4、4、6、5、5 次局部侧访问。其余布局只增加不支持项的计数。
     *
     * @par 预算与后续分配
     * 每次增加访问数前检查剩余预算。共享侧在不同母单元中的访问分别计入。
     * 重复活动引用由枚举阶段检查。对于 N 个活动引用，计数时间为 O(N)，额外空间为 O(1)。
     *
     * @param[in] mesh 提供单元类型和连接的只读网格。
     * @param[in] active 按调用方活动域顺序排列的单元引用。
     * @param[in] limit 正的局部侧访问数上限。
     * @return 两种输出的精确容量。空活动域的两项计数均为零。
     * @throws std::invalid_argument limit 为零。
     * @throws std::out_of_range 活动单元的块号或块内单元号越界。
     * @throws std::length_error 累计局部侧访问数超过 limit。
     *
     * @see emberfield::algorithms::mesh::enumerateFacets
     */
    FacetCounts countFacets(const Mesh& mesh, std::span<const CellRef> active, std::size_t limit);
    /*!
     * @brief 枚举活动单元的局部侧并按可归并的节点键排序。
     *
     * @details 先复制并排序活动引用副本，拒绝重复项。再按 active 的原顺序遍历母单元，
     * 按局部侧号从连接中取出各侧节点。每条记录把节点索引排序，并保存母单元、局部侧号
     * 和本次记录的原始序号。不支持布局的活动单元按原顺序写入 unsupported。
     *
     * @par 排序后的布局
     * 所有记录按有效节点序列作字典序排列，键相同时按原始序号排序。
     * 同一侧的访问因此形成连续段。设 N 为活动引用数、R 为记录数，
     * 两次比较排序的时间开销为 O(N log N + R log R)，每个侧键至多含四个节点。
     *
     * @param[in] mesh 计数阶段使用的同一网格。
     * @param[in] active 计数阶段使用的同一活动单元序列。
     * @param[out] records 恰有 FacetCounts::visits_ 项的可写记录数组。
     * @param[out] unsupported 恰有 FacetCounts::unsupported_ 项的可写引用数组。
     * @param[out] cells 与 active 等长的宿主暂存，用于排序副本和判重。
     * @pre countFacets 已成功。输入保持稳定，三个输出互不重叠且与输入独立。
     * @throws std::invalid_argument 活动引用重复，cells 已被写入并排序。
     *
     * @see emberfield::algorithms::mesh::countFacets
     * @see emberfield::algorithms::mesh::groupFacets
     */
    void enumerateFacets(const Mesh& mesh, std::span<const CellRef> active, std::span<FacetRecord> records,
                         std::span<CellRef> unsupported, std::span<CellRef> cells);
    /*!
     * @brief 比较两个局部侧记录的规范节点键。
     *
     * @param[in] a 第一条记录。
     * @param[in] b 第二条记录。
     * @pre 两条记录的有效节点数均至多为四，节点键按升序排列。
     * @retval true 节点数相等且两个有效前缀逐项相同。
     * @retval false 节点数不同或有效前缀至少有一项不同。
     */
    bool sameFacet(const FacetRecord& a, const FacetRecord& b);

    /*!
     * @brief 把排序后具有相同节点键的记录归并为一个拓扑侧。
     *
     * @details 顺序扫描记录，以首条记录的有效节点前缀建立新侧，按段内顺序复制各条
     * 记录的 FacetUse。归并结果拥有节点和使用数组，调用方可随后释放记录暂存。
     * 每批新侧按键顺序追加，已有元素保留。空记录表直接返回。
     *
     * @par 邻接与成本
     * 一个使用表示相对于本次枚举范围的外侧，两个使用表示两个母元邻接，超过两个的使用
     * 原样保留供上层诊断。若枚举产生了不支持项，调用方应结合该列表评估邻接是否完整。
     * 对 R 条记录，归并扫描及复制耗时 O(R)，每个节点键至多四项。
     *
     * @param[in] records 由 enumerateFacets 生成的排序记录。
     * @param[in,out] facets 在原内容后接收本次生成的拓扑侧。
     * @throws std::bad_alloc 节点表、使用表或输出数组分配失败。此前已追加的侧仍保留。
     *
     * @par 使用示例
     * mesh 与 active 由调用方持有。拓扑结果和不支持项可在暂存释放后继续使用。
     * @code{.cpp}
     * const auto counts = countFacets(mesh, active, limit);
     * std::vector<FacetRecord> records(counts.visits_);
     * std::vector<emberfield::mesh::CellRef> scratch(active.size());
     * emberfield::mesh::FacetTopology topology;
     * topology.unsupported_.resize(counts.unsupported_);
     * enumerateFacets(mesh, active, records, topology.unsupported_, scratch);
     * groupFacets(records, topology.facets_);
     *
     * for (const auto& facet : topology.facets_) {
     *     if (facet.uses_.size() == 1) {
     *         const auto& boundaryUse = facet.uses_.front();
     *         // 可用 boundaryUse 的母单元和侧号准备边界几何。
     *     }
     * }
     * @endcode
     */
    void groupFacets(std::span<const FacetRecord> records, std::vector<emberfield::mesh::Facet>& facets);
} // namespace emberfield::algorithms::mesh
