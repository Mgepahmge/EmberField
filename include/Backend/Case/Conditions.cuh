/**
 * @file include/Backend/Case/Conditions.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立材料、体源、自然边界、规定温度和初温与自由度的关联。
 *
 * @details 从已绑定模型和同源有限元空间出发，准备过程生成压缩的体源关联、按来源排序的自然项和唯一的规定温度自由度。
 * Backend 负责将绑定条件与活动单元、网格外侧和自由度对应，提供带来源的候选数据。Core
 * 按自由度一致性规则合并规定温度与初温， 检查共享自由度的覆盖和取值，并通过借用的诊断对象反馈冲突。
 *
 * 冲突、引用错配和配额超限通过准备诊断报告。成功发布的条件对象保持与空间和绑定定义的共享所有权。
 */
#pragma once
#include <Backend/Case/PreparationOptions.cuh>
#include <Backend/Case/TemperatureSpace.cuh>
namespace emberfield::problem {
    class DirichletConstraints;
    class PreparedConditions;
    class ConditionPreparationResult;
    /*!
     * @brief 合并多个规定温度边界所覆盖的活动自由度。
     *
     * @details
     * 从规定温度边界的活动外侧生成候选记录，按自由度和稳定来源排序。每组检查温度场在指定时间窗内是否等价，保存代表温度以及可用于之后时刻采样的压缩来源映射。Backend
     * 准备几何和来源， Core 负责排序、分组及比较。
     *
     * 输入空间保留全部自由度，约束不改变编号。无规定温度时可返回合法的空约束对象，报告冲突或达到预算时返回空 optional。
     * @param[in] bound 绑定定义。
     * @param[in] space 同源空间。
     * @param[in] maxAssociations 提案访问上限。
     * @param[in] diagnostics 追加诊断。
     * @pre 正预算。
     * @return 有值表示成功（可空约束），冲突nullopt；系统异常传播。
     *
     * @code{.cpp}
     * const auto constraints = buildDirichletConstraints(bound, space, associationLimit, diagnostics);
     * @endcode
     */
    [[nodiscard]] std::optional<DirichletConstraints> buildDirichletConstraints(const BoundCase& bound,
                                                                                const fem::FiniteElementSpace& space,
                                                                                std::size_t maxAssociations,
                                                                                Diagnostics& diagnostics);
    /*!
     * @brief 由单元初温定义建立瞬态全空间温度初值。
     *
     * @details
     * 先确定每个活动单元采用默认场还是唯一的区域覆盖，再把单元的绝对温度分配给其局部自由度。多个单元共用的自由度必须得出相同温度。
     *
     * 所有自由度须被覆盖并与 t0 的规定温度一致。发现冲突会把两方来源写入诊断；调用方只接受成功返回的完整向量。
     * @param[in] bound 绑定瞬态。
     * @param[in] space 同源空间。
     * @param[in] constraints 同源已归并约束。
     * @param[in] maxAssociations DOF访问上限。
     * @param[in] diagnostics 追加诊断。
     * @pre constraints来自相同bound/space。
     * @return 完整全DOF初温，失败nullopt。
     *
     * @code{.cpp}
     * auto initial = buildInitialTemperature(bound, space, constraints, associationLimit, diagnostics);
     * @endcode
     */
    [[nodiscard]] std::optional<std::vector<double>> buildInitialTemperature(const BoundCase& bound,
                                                                             const fem::FiniteElementSpace& space,
                                                                             const DirichletConstraints& constraints,
                                                                             std::size_t maxAssociations,
                                                                             Diagnostics& diagnostics);
    /*!
     * @brief 将绑定的热物理条件整理成组装和时间推进可用的数据。
     *
     * @details
     * 先确认空间与绑定的活动域相符并满足工作配额，随后整理材料行、按单元压缩的体源和按来源排序的外侧项。规定温度按照全局
     * DOF 唯一化； 瞬态还需构造与规定温度一致的初态。
     *
     * 准备过程保留独立诊断。任何条件冲突都会使候选不能发布，调用方可从结果诊断定位具体边界、单元或 DOF。
     * @param[in] bound 绑定所有权。
     * @param[in] space 空间所有权。
     * @param[in] options 正限额与合法策略。
     * @pre 原网格不经可变别名修改。
     * @return 不可变条件或限长诊断；非法策略invalid_argument，资源异常传播。
     *
     * @code{.cpp}
     * auto conditions = prepareConditions(bound, space);
     * @endcode
     */
    [[nodiscard]] ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase> bound,
                                                               std::shared_ptr<const fem::FiniteElementSpace> space,
                                                               const PreparationOptions& options = {});
    /**
     * @class emberfield::problem::DirichletConstraints
     * @brief 保存规定温度自由度与时间场来源。
     *
     * @details
     * dofs_ 严格升序且唯一，temperatures_ 在同一位置保存准备时刻的绝对温度。sourceOffsets_ 与
     * sourceIndices_ 形成压缩分段，每个约束段保存至少一个边界定义来源，以支持下一次实际时刻的重复条件检查。
     *
     * 空间仍包含受约束的自由度。系统准备从本对象读取位置和值，执行消元；瞬态运行可保持位置，重新生成每步温度。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * if (auto constraints = buildDirichletConstraints(bound, space, limit, diagnostics)) {
     *     const auto& fixed = constraints->dofs();
     * }
     * @endcode
     */
    class DirichletConstraints {
    public:
        /*!
         * @brief 规定温度DOF；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.dofs();
         * @endcode
         */
        [[nodiscard]] const std::vector<fem::DofIndex>& dofs() const noexcept { return dofs_; }

        /*!
         * @brief K值；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.temperatures();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& temperatures() const noexcept { return temperatures_; }

        /*!
         * @brief 来源段边界；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.sourceOffsets();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceOffsets() const noexcept { return sourceOffsets_; }

        /*!
         * @brief 边界定义索引；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.sourceIndices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceIndices() const noexcept { return sourceIndices_; }

    private:
        DirichletConstraints() = default; //!< 仅条件工厂候选。
        friend class PreparedConditions;
        friend std::optional<DirichletConstraints>
        buildDirichletConstraints(const BoundCase&, const fem::FiniteElementSpace&, std::size_t, Diagnostics&);
        std::vector<fem::DofIndex> dofs_; //!< 严格递增DOF。
        std::vector<double> temperatures_; //!< 与DOF等长。
        std::vector<std::size_t> sourceOffsets_{0}; //!< 每个DOF来源段。
        std::vector<std::size_t> sourceIndices_; //!< 唯一边界定义索引。
    };
    /**
     * @class emberfield::problem::NaturalBoundaryTerm
     * @brief 连接一条自然边界定义与一个活动域外侧。
     *
     * @details
     * definitionIndex_ 指向原算例边界，facetIndex_ 指向活动拓扑中的侧，use_
     * 指定母元和局部侧。局部迹编号和全局编号逐项对应， 供侧积分和全局符号模板共享顺序。
     *
     * 此对象是一条可重复采样的关系，数值取自本项定义或当前时刻快照。更换空间或拓扑后应重新准备关联。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * const auto& term = conditions.naturalTerms().at(0);
     * const auto& dofs = term.globalDofs();
     * @endcode
     */
    class NaturalBoundaryTerm {
    public:
        /*!
         * @brief 边界定义行；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.definitionIndex();
         * @endcode
         */
        [[nodiscard]] std::size_t definitionIndex() const noexcept { return definitionIndex_; }

        /*!
         * @brief 拓扑侧行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.facetIndex();
         * @endcode
         */
        [[nodiscard]] std::size_t facetIndex() const noexcept { return facetIndex_; }

        /*!
         * @brief 母单元侧；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.use();
         * @endcode
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 迹到母局部序；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.parentLocalDofs();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 有序全局迹DOF；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.globalDofs();
         * @endcode
         */
        [[nodiscard]] const std::vector<fem::DofIndex>& globalDofs() const noexcept { return globalDofs_; }

    private:
        NaturalBoundaryTerm() = default; //!< 仅条件工厂候选。
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase>,
                                                            std::shared_ptr<const fem::FiniteElementSpace>,
                                                            const PreparationOptions&);
        std::size_t definitionIndex_{}; //!< 定义行。
        std::size_t facetIndex_{}; //!< 外侧行。
        mesh::FacetUse use_; //!< 母单元侧。
        std::vector<std::size_t> parentLocalDofs_; //!< 侧到母局部顺序。
        std::vector<fem::DofIndex> globalDofs_; //!< 全局侧顺序。
    };
    /**
     * @class emberfield::problem::PreparedConditions
     * @brief 保存同源空间上的材料、源和边界关联。
     *
     * @details
     * 每个活动单元有一个材料索引及可变长度体源段。自然项按来源与侧组织，规定温度使用唯一全局编号，瞬态模型还持有全长初值。组装查询这些关系，
     * 无需每批重新解析区域。
     *
     * 对象共享 BoundCase 和 FiniteElementSpace，提供只读引用。发布前检查冲突和预算；无效候选通过诊断返回。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto result = prepareConditions(bound, space);
     * if (result.ok()) {
     *     const auto& constraints = result.conditions()->constraints();
     * }
     * @endcode
     */
    class PreparedConditions {
    public:
        /*!
         * @brief 绑定来源；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.bound();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const BoundCase>& bound() const noexcept { return bound_; }

        /*!
         * @brief 空间来源；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.space();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const fem::FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 单元材料行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.materialIndices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& materialIndices() const noexcept { return materialIndices_; }

        /*!
         * @brief 单元源关联偏移；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.sourceOffsets();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceOffsets() const noexcept { return sourceOffsets_; }

        /*!
         * @brief 源定义行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.sourceIndices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceIndices() const noexcept { return sourceIndices_; }

        /*!
         * @brief 自然侧项；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.naturalTerms();
         * @endcode
         */
        [[nodiscard]] const std::vector<NaturalBoundaryTerm>& naturalTerms() const noexcept { return naturalTerms_; }

        /*!
         * @brief 唯一规定温度；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.constraints();
         * @endcode
         */
        [[nodiscard]] const DirichletConstraints& constraints() const noexcept { return constraints_; }

        /*!
         * @brief 瞬态全DOF初态；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.initialTemperature();
         * @endcode
         */
        [[nodiscard]] const std::optional<std::vector<double>>& initialTemperature() const noexcept {
            return initialTemperature_;
        }

    private:
        PreparedConditions() = default; //!< 仅工厂候选。
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase>,
                                                            std::shared_ptr<const fem::FiniteElementSpace>,
                                                            const PreparationOptions&);
        std::shared_ptr<const BoundCase> bound_; //!< 定义共享所有权。
        std::shared_ptr<const fem::FiniteElementSpace> space_; //!< 同源空间。
        std::vector<std::size_t> materialIndices_; //!< 逐活动行材料。
        std::vector<std::size_t> sourceOffsets_; //!< 关联行指针。
        std::vector<std::size_t> sourceIndices_; //!< 单元内源定义。
        std::vector<NaturalBoundaryTerm> naturalTerms_; //!< 单个条件/侧关联。
        DirichletConstraints constraints_; //!< 规定温度。
        std::optional<std::vector<double>> initialTemperature_; //!< 瞬态初态。
    };
    /**
     * @class emberfield::problem::ConditionPreparationResult
     * @brief 条件准备结果，截断诊断也不能变为成功。
     * @code{.cpp}
     * // bound 与 space 从同一份输入构建，局部自由度布局已经固定。
     * const auto result = prepareConditions(bound, space);
     * if (!result.ok()) {
     *     const auto& diagnostics = result.diagnostics();
     *     // 将诊断交给调用者并结束准备。
     *     return;
     * }
     *
     * const auto& conditions = *result.conditions();
     * const auto& constraints = conditions.constraints();
     * const auto constrainedCount = constraints.dofs().size();
     * @endcode
     */
    class ConditionPreparationResult {
    public:
        /*!
         * @brief 初始化诊断预算。
         * @param[in] limit 正上限。
         * @pre limit>0。
         * @note 无返回值。
         * @code{.cpp}
         * ConditionPreparationResult r(100);
         * @endcode
         */
        explicit ConditionPreparationResult(std::size_t limit) : diagnostics_(limit) {}
        /*!
         * @brief 完整条件对象；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.conditions();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const PreparedConditions>& conditions() const noexcept {
            return conditions_;
        }
        /*!
         * @brief 本次诊断；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.diagnostics();
         * @endcode
         */
        [[nodiscard]] const Diagnostics& diagnostics() const noexcept { return diagnostics_; }
        /*!
         * @brief 条件是否成功；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.ok();
         * @endcode
         */
        [[nodiscard]] bool ok() const noexcept { return conditions_ && !diagnostics_.hasErrors(); }

    private:
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase>,
                                                            std::shared_ptr<const fem::FiniteElementSpace>,
                                                            const PreparationOptions&);
        std::shared_ptr<const PreparedConditions> conditions_; //!< 仅全成功非空。
        Diagnostics diagnostics_; //!< 限长诊断。
    };
} // namespace emberfield::problem
