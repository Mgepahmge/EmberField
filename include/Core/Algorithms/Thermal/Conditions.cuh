/**
 * @file include/Core/Algorithms/Thermal/Conditions.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 合并活动域中重复提出的规定温度。
 *
 * @details
 * 按自由度和稳定的来源键排列候选，比较同一自由度上的温度场在时间窗内是否等价，并保留每项的压缩来源列表。冲突由调用方借入的处理动作附加算例诊断。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <algorithm>
#include <concepts>
#include <span>
#include <stdexcept>
#include <tuple>

namespace emberfield::algorithms::thermal {
    struct PrescribedTemperature {
        std::uint64_t dof_; //!< 全局编号。
        double value_; //!< 规范化K值。
        std::size_t definition_; //!< 来源定义。
        emberfield::mesh::FacetUse use_; //!< 来源侧。
    };

    /*!
     * @brief 归并同一自由度的规定温度并保留来源。
     *
     * @details
     * 候选按自由度、边界定义和母元侧排序。每个组的首项作为参考温度和首个场，随后用算例的比较时间窗核对其他来源。每组保存唯一自由度、温度和有序去重的来源列表。
     *
     * 发现冲突仍继续遍历以便调用方收集有界诊断。函数返回 false 时输出是部分或带冲突的候选，Backend
     * 只应发布通过检查的结果。
     *
     * @tparam Conflict 接收同一自由度两个候选的冲突处理类型。
     * @param[in,out] proposals 将按自由度和边界来源重新排序的候选表。
     * @param[in] definition 保存规定温度场和时间窗口的定义。
     * @param[in,out] dofs 追加的有序唯一自由度。
     * @param[in,out] temperatures 与自由度对齐的 K 值。
     * @param[in,out] sourceOffsets 追加的分段边界，空结果起始处应已有 0。
     * @param[in,out] sourceIndices 追加的边界来源下标。
     * @param[in] conflict 处理参考候选与冲突候选的借入回调。
     * @pre 候选都引用当前定义中的规定温度边界；输出数组属于同一个候选上下文。
     * @return 全部组一致时返回 true；出现冲突则为 false。
     *
     * @code{.cpp}
     * const bool valid = mergePrescribedTemperatures(proposals, definition, dofs, values, offsets, sources,
     * onConflict);
     * @endcode
     */
    template <class Conflict>
        requires std::invocable<Conflict&, const PrescribedTemperature&, const PrescribedTemperature&>
    bool mergePrescribedTemperatures(std::span<PrescribedTemperature> proposals,
                                     const problem::CaseDefinition& definition, std::vector<std::uint64_t>& dofs,
                                     std::vector<double>& temperatures, std::vector<std::size_t>& sourceOffsets,
                                     std::vector<std::size_t>& sourceIndices, Conflict conflict) {
        using problem::TemperatureBoundary;
        bool consistent = true;
        std::sort(proposals.begin(), proposals.end(),
                  [](const PrescribedTemperature& a, const PrescribedTemperature& b) {
                      return std::tie(a.dof_, a.definition_, a.use_.cell_, a.use_.localSide_) <
                          std::tie(b.dof_, b.definition_, b.use_.cell_, b.use_.localSide_);
                  });
        for (std::size_t begin = 0; begin < proposals.size();) {
            auto end = begin + 1;
            while (end < proposals.size() && proposals[end].dof_ == proposals[begin].dof_) {
                ++end;
            }
            const auto& first = proposals[begin];
            dofs.push_back(first.dof_);
            temperatures.push_back(first.value_);
            std::optional<std::size_t> last;
            for (auto i = begin; i < end; ++i) {
                const auto& p = proposals[i];
                const auto& firstField =
                    std::get<TemperatureBoundary>(definition.boundaries_[first.definition_].value_).temperature_;
                const auto& otherField =
                    std::get<TemperatureBoundary>(definition.boundaries_[p.definition_].value_).temperature_;
                if (!equivalentFields(firstField, otherField, definition.time_ ? definition.time_->start_ : 0,
                                      definition.time_ ? definition.time_->end_ : 0)) {
                    consistent = false;
                    conflict(first, p);
                }
                if (!last || *last != p.definition_) {
                    sourceIndices.push_back(p.definition_);
                    last = p.definition_;
                }
            }
            sourceOffsets.push_back(sourceIndices.size());
            begin = end;
        }
        return consistent;
    }

    /*!
     * @brief 将逐单元初温归并到唯一全局自由度。
     * @details 按活动行顺序采样每个单元，再访问其全局自由度。第一次遇到自由度时记录来源行及温度。
     * 后续值以首次写入为准作精确比较，发现冲突时报告两行和值，保留首次写入并继续扫描。
     * 最后按自由度索引报告全部未覆盖位置。临时来源表的长度等于自由度数。
     * @tparam CellDofs 以活动行号返回全局自由度范围的可调用类型。
     * @tparam CellTemperature 以活动行号返回初温值的可调用类型。
     * @tparam Conflict 接收自由度、首个来源行、冲突行及对应温度的回调类型。
     * @tparam Uncovered 接收未覆盖自由度索引的回调类型。
     * @param[in] cellCount 待扫描的活动行数。
     * @param[in] cellDofs 提供每行的全局自由度，范围在本行访问期间有效。
     * @param[in] cellTemperature 提供当前行已解析的初温，单位 K。
     * @param[in,out] temperature 调用方分配的全局温度候选，未覆盖槽保留进入时的值。
     * @param[in] conflict 为不一致的来源记录诊断。
     * @param[in] uncovered 为未覆盖位置记录诊断。
     * @return 全部自由度覆盖且来源一致时为 true。
     * @throws std::logic_error 全局自由度超出输出范围。
     * @note 出现冲突、缺项或回调异常时，候选可能已部分写入。Backend 应在发布前另行核对规定温度。
     *
     * @code{.cpp}
     * // dofsForCell 和 initialForCell 读取同一有限元空间的活动行。
     * const bool consistent =
     *     mergeInitialTemperatures(cellCount, dofsForCell, initialForCell, candidate, onConflict, onUncovered);
     * if (consistent) {
     *     // 核对规定温度后再接受 candidate。
     * }
     * @endcode
     */
    template <class CellDofs, class CellTemperature, class Conflict, class Uncovered>
        requires std::invocable<CellDofs&, std::size_t> && std::invocable<CellTemperature&, std::size_t> &&
        std::invocable<Conflict&, std::uint64_t, std::size_t, std::size_t, double, double> &&
        std::invocable<Uncovered&, std::size_t>
    bool mergeInitialTemperatures(std::size_t cellCount, CellDofs cellDofs, CellTemperature cellTemperature,
                                  std::span<double> temperature, Conflict conflict, Uncovered uncovered) {
        std::vector<std::optional<std::size_t>> firstCell(temperature.size());
        bool consistent = true;
        for (std::size_t row = 0; row < cellCount; ++row) {
            const double value = cellTemperature(row);
            for (const auto dof : cellDofs(row)) {
                if (dof >= temperature.size()) {
                    throw std::logic_error("空间DOF超出宿主索引范围");
                }
                const auto index = static_cast<std::size_t>(dof);
                if (!firstCell[index]) {
                    firstCell[index] = row;
                    temperature[index] = value;
                }
                else if (temperature[index] != value) {
                    consistent = false;
                    conflict(dof, *firstCell[index], row, temperature[index], value);
                }
            }
        }
        for (std::size_t i = 0; i < firstCell.size(); ++i) {
            if (!firstCell[i]) {
                consistent = false;
                uncovered(i);
            }
        }
        return consistent;
    }
} // namespace emberfield::algorithms::thermal
