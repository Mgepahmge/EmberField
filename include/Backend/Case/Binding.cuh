/**
 * @file include/Backend/Case/Binding.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 把物理定义和网格归并为可核对的绑定结果。
 *
 * @details
 * 绑定器解析活动域、材料和边界选择，在共享网格上记录关联、米制坐标和外侧拓扑。绑定结果保留指向原定义索引的映射，后续空间及条件准备可以定位失败的物理对象。
 *
 * 诊断、能力查询和仍待后续阶段验证的条件与绑定对象分开报告。只有检查成功的完整候选才以只读共享对象发布。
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
     * @brief 显式记录尚未完成的计算前提。
     * @code{.cpp}
     * PendingCheck p{PendingKind::Geometry, "检查Jacobian和外法向"};
     * @endcode
     */
    struct PendingCheck {
        PendingKind kind_; //!< 待检阶段。
        std::string message_; //!< 尚未证明的性质。
    };
    /**
     * @struct emberfield::problem::BoundSelection
     * @brief 条件到网格单元的去重映射，保持定义顺序。
     * @code{.cpp}
     * BoundSelection s;
     * s.definitionIndex_ = 0;
     * @endcode
     */
    struct BoundSelection {
        std::size_t definitionIndex_{}; //!< 所属定义数组索引。
        std::vector<mesh::CellRef> cells_; //!< 已解析的单元成员。
        std::vector<std::size_t> facets_; //!< 边界对应的活动拓扑侧索引，拓扑未完成时为空。
    };
    /**
     * @struct emberfield::problem::CapabilityReport
     * @brief 不同阶段的能力诊断，不使合法定义被误认为可执行。
     * @code{.cpp}
     * bool ready = report.executable();
     * @endcode
     */
    struct CapabilityReport {
        Diagnostics diagnostics_; //!< 已知后端不支持的组合。
        std::vector<PendingCheck> pending_; //!< 尚未完成的检查及执行组件。
        /*!
         * @brief 查询执行前提是否全部成立；无参数无额外前提。
         * @return 无能力错误且无待检项时为true。
         * @code{.cpp}
         * auto ready = r.executable();
         * @endcode
         */
        [[nodiscard]] bool executable() const noexcept { return !diagnostics_.hasErrors() && pending_.empty(); }
    };
    /**
     * @struct emberfield::problem::BindingData
     * @brief 完整绑定构建值，由bindCase临时构造，不直接公开为已验证结果。
     * @code{.cpp}
     * BindingData data;
     * data.mesh_ = mesh;
     * @endcode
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
     * @brief 持有绑定成功的算例快照、网格和活动域关系。
     *
     * @details
     * 绑定完成的对象保留定义、只读网格和输入关联，不依赖原定义的生命周期。区域、边界及材料来源用原定义和网格的连续索引记录，坐标已按物理比例转换为米。
     *
     * 后续空间准备必须复用原网格和相同活动行。绑定成功表示引用和基础关系已核实，后续步骤通过各自的候选继续确认几何、离散与组装条件。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto result = bindCase(definition, mesh);
     * if (result.bound_) {
     *     auto space = buildTemperatureSpace(*result.bound_);
     * }
     * @endcode
     */
    class BoundCase {
    public:
        /*!
         * @brief 查询只读绑定数据；无参数无前提。
         * @return 受当前对象生命周期限制的引用。
         * @code{.cpp}
         * auto& d = bound.data();
         * @endcode
         */
        [[nodiscard]] const BindingData& data() const noexcept { return data_; }
        /*!
         * @brief 获取已缩放的米制坐标。
         * @param[in] node 网格连续节点索引。
         * @pre 索引有效。
         * @return 新坐标值；越界抛out_of_range。
         * @code{.cpp}
         * auto x = bound.position(0);
         * @endcode
         */
        [[nodiscard]] std::array<double, 3> position(mesh::Index node) const;

    private:
        /*!
         * @brief 接管已验证的候选结果。
         * @param[in] data 候选值。
         * @pre 仅绑定器可调用。
         * @note 无返回值。
         * @code{.cpp}
         * BoundCase c(std::move(data));
         * @endcode
         */
        explicit BoundCase(BindingData data) : data_(std::move(data)) {}
        friend BindResult bindCase(const CaseDefinition&, std::shared_ptr<const mesh::Mesh>, CaseLimits);
        BindingData data_; //!< 不可变公开的拥有数据。
    };
    /**
     * @struct emberfield::problem::BindResult
     * @brief 绑定成功值与诊断；失败不产生半可用对象。
     * @code{.cpp}
     * if (result.diagnostics_.hasErrors()) {
     *     return;
     * }
     * @endcode
     */
    struct BindResult {
        std::shared_ptr<const BoundCase> bound_; //!< 成功对象；错误时为空。
        Diagnostics diagnostics_; //!< 身份绑定错误与警告，区别于后端能力报告。
    };
    /*!
     * @brief 将内存热模型绑定到一份共享网格。
     *
     * @details
     * 先验证算例语义和资源限额，再建立物理组索引、选择活动单元并解析关联。材料须覆盖活动域，边界需能映射到合法的活动域侧；绑定同时为活动节点构造一次米制坐标。
     *
     * 候选保留原定义下标与网格标签，供后续空间和条件诊断定位。只有无错误时发布
     * BoundCase，能力报告中的待处理检查依次交给空间、积分或组装步骤。
     * @param[in] definition 定义，成功后保存独立快照。
     * @param[in] mesh 不可变网格共享所有权。
     * @param[in] limits 记录/选择器/诊断限额。
     * @pre 限额为正；mesh不得通过其他可变别名被并发修改。
     * @return 绑定与诊断；输入错误无绑定值，能力不足留在绑定的capability中。
     * @throws std::invalid_argument 非法限额；标准资源异常向上传递。
     *
     * @code{.cpp}
     * auto binding = bindCase(definition, mesh);
     * if (binding.bound_) {
     *     auto space = buildTemperatureSpace(*binding.bound_);
     * }
     * @endcode
     */
    [[nodiscard]] BindResult bindCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                      CaseLimits limits = {});
} // namespace emberfield::problem
