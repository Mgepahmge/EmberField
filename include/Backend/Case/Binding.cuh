/**
 * @file include/Backend/Case/Binding.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将内存算例的活动域和物理条件绑定到共享网格。
 *
 * @details
 * 绑定解析物理组成员并建立活动域、材料与条件索引。它核对有效域、外侧拓扑和几何量纲的基本约束，保留定义索引和原网格身份，供空间编号与热条件准备继续使用。
 */
#pragma once
#include <Backend/Case/Validation.cuh>
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <memory>

namespace emberfield::problem {
    /**
     * @enum PendingKind
     * @brief 仍需后续组件完成的阻断检查类型。
     */
    enum class PendingKind {
        FacetTopology, //!< 构造侧拓扑。
        Geometry, //!< 构造几何。
        DegreesOfFreedom, //!< 建立自由度。
        Solvability, //!< 检查可解性。
        Assembly, //!< 组装离散系统。
        ResultOutput //!< 输出结果。
    };

    /**
     * @struct emberfield::problem::PendingCheck
     * @brief 记录绑定报告中交由后续阶段核对的事项。
     */
    struct PendingCheck {
        PendingKind kind_; //!< 待检阶段。
        std::string message_; //!< 尚未证明的性质。
    };

    /**
     * @struct emberfield::problem::BoundSelection
     * @brief 保存单条定义到网格成员的映射。
     *
     * @details
     * definitionIndex_ 指向映射所属的原定义数组。源和初温覆盖主要使用
     * cells_。边界在拓扑可用时还记录匹配的活动域侧，侧索引由同一 BindingData 的 topology_ 解释。
     */
    struct BoundSelection {
        std::size_t definitionIndex_{}; //!< 所属定义数组索引。
        std::vector<mesh::CellRef> cells_; //!< 已解析的单元成员。
        std::vector<std::size_t> facets_; //!< 边界对应的活动拓扑侧索引，拓扑未完成时为空。
    };

    /**
     * @struct emberfield::problem::CapabilityReport
     * @brief 记录当前绑定快照的能力诊断和后续检查。
     *
     * @details
     * 几何、自由度与系统等检查由各后续入口执行。该快照保留绑定时的状态，后续入口各自返回报告。
     */
    struct CapabilityReport {
        Diagnostics diagnostics_; //!< 已知后端不支持的组合。
        std::vector<PendingCheck> pending_; //!< 尚未完成的检查及执行组件。

        /*!
         * @brief 判断当前能力报告是否已满足全部执行前提。
         * @return 无能力错误且无待检项时为 true。
         */
        [[nodiscard]] bool executable() const noexcept { return !diagnostics_.hasErrors() && pending_.empty(); }
    };

    /**
     * @struct emberfield::problem::BindingData
     * @brief 持有绑定所需的输入快照和按索引对应的活动域关系。
     *
     * @details
     * active_ 的行序用于 materialIndices_，后者引用 definition_.materials_。三个 BoundSelection
     * 数组各自引用对应定义类别。侧拓扑按活动单元建立，因而外侧表示只属于一个活动母单元的侧。拓扑和边界关联完整时，绝热列表以相同的侧索引保存未覆盖外侧。
     *
     * 实体索引各有自己的作用域。活动行索引的是 active_，其中的 CellRef 才用于查询 Mesh 的块及块内行。materialIndices_
     * 指向材料表，sources_ 中的 definitionIndex_ 指向源定义。外侧的用途和母单元要从 topology_ 读取，facets_
     * 中的编号索引的是共享拓扑表。
     */
    struct BindingData {
        std::shared_ptr<const mesh::Mesh> mesh_; //!< 不可变网格所有权。
        CaseDefinition definition_; //!< 定义快照。
        std::vector<mesh::CellRef> active_; //!< 活动单元稳定顺序。
        std::vector<std::size_t> materialIndices_; //!< 与active等长的材料索引。
        std::vector<BoundSelection> sources_; //!< 各源成员，不互相覆盖。
        std::vector<BoundSelection> boundaries_; //!< 各边界成员及侧映射。
        std::vector<BoundSelection> initialOverrides_; //!< 初温覆盖映射。
        mesh::FacetTopology topology_; //!< 独立活动域拓扑。
        std::vector<std::size_t> insulatedFacets_; //!< 未显式指定条件的外侧，仅拓扑完整时有效。
        CapabilityReport capability_; //!< 后续执行能力与前提。
    };
    struct BindResult;

    /**
     * @class emberfield::problem::BoundCase
     * @brief 持有通过绑定检查的算例、活动网格和物理引用。
     *
     * @details
     * 工厂复制定义并共享原网格，使用原网格的块索引、块内行和节点索引记录关系。输入定义离开作用域后仍可使用结果。position()
     * 按需读取坐标并乘以比例，网格保留原始单位。
     *
     * 空间构建沿 active_
     * 的顺序建立温度自由度。后续准备会验证原网格对象及活动行顺序，因此应从本对象构建空间，并在网格或物理定义变更后重新绑定。data()
     * 返回值的借用期受对象生命周期限制，复制工厂返回的共享指针可延长其生命周期。
     *
     * @par 绑定结果的有效范围
     *
     * 绑定成功确认已解析输入关系，capability_ 另外保留后续热计算的支持范围和待检项。调用方可携带同一绑定对象进入
     * buildTemperatureSpace() 和
     * prepareThermalCase()，使用各阶段返回值判断编号或热准备是否成功。能力报告为绑定时取得的快照，重新准备会产生自己的阶段诊断。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::optional<std::array<double, 3>> firstActivePosition(
     *     const emberfield::problem::CaseDefinition& definition,
     *     const std::shared_ptr<const emberfield::mesh::Mesh>& mesh) {
     *     const auto result = emberfield::problem::bindCase(definition, mesh);
     *     if (!result.bound_) {
     *         return std::nullopt;
     *     }
     *
     *     const auto& data = result.bound_->data();
     *     const auto cell = data.active_.front();
     *     const auto nodes = data.mesh_->connectivity(cell.block_, cell.element_);
     *     return result.bound_->position(nodes.front());
     * }
     * @endcode
     */
    class BoundCase {
    public:
        /*!
         * @brief 借用定义快照、网格和已解析关联。
         * @return 当前绑定对象持有的只读数据引用。
         */
        [[nodiscard]] const BindingData& data() const noexcept { return data_; }

        /*!
         * @brief 按连续网格节点索引读取米制坐标。
         * @param[in] node 零基节点数组索引。
         * @return 各坐标分量乘以算例坐标比例后的值。
         * @throws std::out_of_range node 超出节点数组范围。
         */
        [[nodiscard]] std::array<double, 3> position(mesh::Index node) const;

    private:
        /*!
         * @brief 移入工厂已经校验的绑定候选。
         * @param[in] data 准备发布的网格所有权、定义快照和关系表。
         */
        explicit BoundCase(BindingData data) : data_(std::move(data)) {}

        friend BindResult bindCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                   CaseLimits limits);
        BindingData data_; //!< 不可变公开的拥有数据。
    };

    /**
     * @struct emberfield::problem::BindResult
     * @brief 保存绑定结果及本次错误和警告。
     *
     * @details
     * 存在绑定错误时 bound_ 为空。成功时也可能有未使用材料、缺省绝热等警告。绑定快照中的能力报告可通过
     * BoundCase::data() 单独查询。
     */
    struct BindResult {
        std::shared_ptr<const BoundCase> bound_; //!< 成功对象；错误时为空。
        Diagnostics diagnostics_; //!< 身份绑定错误与警告，区别于后端能力报告。
    };

    /*!
     * @brief 将内存算例的活动域、材料和热条件解析到共享网格。
     *
     * @details
     * 先校验定义和限额，再检查网格及其分区所有权。不能证明单元完整且唯一归属的多分区或幽灵输入会被拒绝。建立物理组索引后，解析活动域并检查活动单元节点重复、米制坐标范围和二维平面容差。
     *
     * @par 材料和体条件
     * 每个活动单元须被恰好一条材料分配覆盖。源和初温覆盖须引用活动单元，体源可在同一单元上累加，多个初温覆盖选中同一单元会报告错误。结果保留各定义的原始数组下标。
     *
     * @par 活动外侧
     * 边界元素按规范节点键匹配活动域唯一外侧。检查非流形拓扑、规定温度与自然项覆盖，以及自然项叠加策略。侧拓扑和关联完整时收集未覆盖外侧并发出缺省绝热警告。
     *
     * @par 预算与诊断顺序
     *
     * 物理组索引、各次选择器解析、所有选区返回成员的累计数以及活动拓扑构建，均各自使用
     * maxValues_。同一条物理组选择重复用于不同定义时，每次返回的成员都计入累计。索引或拓扑超限转换为 /mesh 下的
     * RESOURCE_LIMIT。
     *
     * 低维单元按排序后的节点索引匹配母侧，输入低维单元的节点排列可以不同。同侧多个规定温度需在整个分析区间等价，活动域不同侧共享自由度时的约束一致性随后在温度空间上核对。无法匹配的外侧属于绑定错误，不受支持的元型和边界布局另有能力诊断。
     *
     * @param[in] definition 算例定义，绑定候选保存其副本。
     * @param[in] mesh 共享网格。空指针通过诊断报告。
     * @param[in] limits 定义、索引、选择器和诊断等预算。
     * @pre 使用期间保持网格对象及索引不变。
     * @return 只读绑定和诊断。能力检查记录位于成功对象内部。
     * @throws std::invalid_argument 任一限额为零。
     * @see BoundCase
     */
    [[nodiscard]] BindResult bindCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                      CaseLimits limits = {});
} // namespace emberfield::problem
