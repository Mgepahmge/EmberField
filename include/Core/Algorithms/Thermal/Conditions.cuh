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
    /**
     * @struct emberfield::algorithms::thermal::PrescribedTemperature
     * @brief 记录一个边界侧对全局温度自由度提出的约束候选。
     *
     * @details value_ 保存准备时刻的绝对温度，definition_ 可用于重新取得完整时变温度场。
     * use_ 保留网格侧身份，使多个边界在共享节点提出不同条件时能够定位冲突。
     * 一个自由度可以具有多个候选，归并算法负责排序、比较场函数并生成唯一约束与来源关联。
     */
    struct PrescribedTemperature {
        std::uint64_t dof_; //!< 活动有限元空间的全局自由度编号。
        double value_; //!< 准备时刻的绝对温度，单位 K。
        std::size_t definition_; //!< 算例边界定义数组中的下标。
        emberfield::mesh::FacetUse use_; //!< 提出约束的母单元和局部侧。
    };

    /*!
     * @brief 归并活动空间的规定温度候选并检查来源场等价。
     *
     * @details
     * 先按全局自由度、边界定义编号、母单元引用及局部侧编号排序。每个连续自由度组以第一项为参考，追加唯一自由度和参考温度。逐项取得规定温度标量场，使用
     * equivalentFields 在瞬态起止区间或稳态零时刻进行比较，发现冲突时调用 conflict 并继续。
     *
     * 来源编号随组内顺序去重后追加至 sourceIndices，每组结束追加当前索引总长度到 sourceOffsets。排序成本 O(P log
     * P)，另有各场的比较成本。返回 false 时仍可能形成完整的候选关联，但温度值不能视为一致；调用者负责后续发布判断。
     *
     * @par 候选的来源身份
     * 同一活动自由度可能由于共享边、共享面或边界定义重叠而出现多个候选。
     * 每项既保存准备时刻的数值和全局编号，也保存定义下标与提出条件的网格侧。
     * 排序键使用 dof_、definition_、use_.cell_、use_.localSide_，
     * 使同一自由度形成连续组，同一定义的多侧来源也相邻。
     *
     * @par 逐组验证与输出
     * 1. 找出当前连续组的结束位置，以排序后首项作为参考并追加 dof_ 和 value_。
     * 2. 从 definition 中读取参考场及当前候选对应的 TemperatureBoundary 字段。
     *    若定义含 time_，比较整个起止区间。稳态则比较 0 s。
     *    equivalentFields 检查双方定义节点形成的联合分段，并兼顾保持前值曲线的左极限。
     *    因此初始值相同而后续曲线不同的两个来源仍会被报告为冲突。
     * 3. 每发现一次不等价就将 consistent置为 false 并调用 conflict(first,p)，
     *    后续候选仍继续检查，回调可以利用双方的母元侧身份记录诊断。
     * 4. 当前组内沿定义编号去重，追加唯一来源至 sourceIndices。
     *    组完成后追加来源数组当前总长度至 sourceOffsets。
     *
     * @par 压缩关联及后续使用
     * 例如自由度 7 来自定义 1、1、3，且三个候选均一致，则输出温度只占一项，
     * 来源段保存 {1,3}。同一全局约束的定义来源可在每个时刻重新采样，
     * 再由 resolveThermalConstraints 检查当时的样本是否一致。
     * 输出容器使用追加语义，首次调用通常从空 dofs、temperatures、sourceIndices
     * 和仅含零的 sourceOffsets 开始。冲突或回调异常时输出可能已经写入部分候选。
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
     * std::vector<std::uint64_t> dofs;
     * std::vector<double> values;
     * std::vector<std::size_t> offsets{0};
     * std::vector<std::size_t> sources;
     * auto onConflict = [](const PrescribedTemperature& first,
     *                      const PrescribedTemperature& other) {
     *     // 利用 first 和 other 的来源身份记录诊断。
     * };
     * const bool valid =
     *     mergePrescribedTemperatures(proposals, definition, dofs, values, offsets, sources, onConflict);
     * if (valid) {
     *     // dofs 和 values 可用于建立本阶段的约束布局，offsets 和 sources 保留运行期关联。
     * }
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
     * @brief 将活动单元初温归并至全局节点温度候选。
     *
     * @details
     * 创建与输出温度等长的 optional
     * 来源行表。按活动单元行序读取初温及局部自由度，首次访问某全局编号时保存来源行和初温；后续访问使用精确数值比较，冲突时传入首行、当前行及两个温度调用回调，继续保留首次写入。
     *
     * 遍历完成后扫描来源行表，对未覆盖编号调用
     * uncovered，未覆盖槽保留原内容。返回值同时反映一致性及完整覆盖。时间成本与局部自由度访问总数及全局自由度数线性相关，额外空间为每全局自由度一个可选来源行。越界立即抛出
     * logic_error，回调异常直接传播。
     *
     * @par 全局归并与诊断
     * firstCell 以全局自由度编号索引，初始时每个可选来源行均为空。
     * 若某个节点尚未出现，则写入其单元行和当前单元的初温。
     * 若已出现，则保留首次写入值，并在不相等时报告自由度、首行、当前行和两个初温。
     * 因此两个相邻单元可以共享温度未知量，但必须给共享节点一致的初始状态。
     * 所有单元扫描后，对从未出现的自由度逐项调用 uncovered。
     * 本函数不会自动填充这些节点，调用方需要处理缺失定义。
     * 回调按值传入，可捕获上层诊断收集器。非法自由度索引立即中断扫描，
     * 正常返回 false 时仍保留已经建立的首值和来源诊断。
     *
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
