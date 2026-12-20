/**
 * @file include/Backend/Case/Conditions.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将绑定的材料和热条件转换为温度空间上的关联。
 *
 * @details
 * 体条件沿活动单元行排列，自然边界沿外侧和定义排列，规定温度与瞬态初值沿全局自由度排列。准备阶段保存可追溯的原定义索引，并检查共享自由度能否接受唯一温度。
 */
#pragma once
#include <Backend/Case/PreparationOptions.cuh>
#include <Backend/Case/TemperatureSpace.cuh>

namespace emberfield::problem {
    class DirichletConstraints;
    class PreparedConditions;
    class ConditionPreparationResult;
    /*!
     * @brief 从规定温度边界提取并归并全局约束。
     *
     * @details
     * 核对原网格、活动行和支持的温度元型。先验证每条规定温度选中的侧有唯一活动母单元，并累计迹自由度访问数。预算检查完成后，每个不同的边界定义与侧组合产生一组提案，温度取瞬态起点或稳态时刻零。
     *
     * 提案按全局自由度、定义下标、母单元和局部侧排序。共享自由度上的场在整个分析区间比较，检查区间端点及曲线节点，对阶跃同时检查左极限。不同来源只有在场值一致时才可共用一个约束。结果保存升序自由度、起始值和去重的定义索引，以便后续重新采样。冲突诊断包含边界来源和可用的持久节点标签。
     *
     * @par 来源归并与空约束
     *
     * 同一条边界经多个侧覆盖同一自由度时，只保留一个定义来源。不同定义的比较使用分析区间内的时间节点及分段左极限，因此起点相同、后续发生跳变的条件仍可能冲突。成功时来源段可用于逐步重新取样。无规定温度时偏移数组仍含首项零，便于与非空情况采用相同的分段读法。
     *
     * @param[in] bound 提供规定温度定义及活动域的侧拓扑。
     * @param[in] space 与 bound 共享网格、活动行和离散方式的温度空间。
     * @param[in] maxAssociations 展开前允许的迹自由度访问总数。
     * @param[in,out] diagnostics 追加同源、侧、预算和温度冲突诊断。
     * @return 归并后的约束。没有规定温度时返回含空约束的 optional，检查失败时返回 std::nullopt。
     * @throws std::invalid_argument maxAssociations 为零。
     */
    [[nodiscard]] std::optional<DirichletConstraints> buildDirichletConstraints(const BoundCase& bound,
                                                                                const fem::FiniteElementSpace& space,
                                                                                std::size_t maxAssociations,
                                                                                Diagnostics& diagnostics);
    /*!
     * @brief 将瞬态单元初温归并为全空间温度向量。
     *
     * @details
     * 检查空间同源性和瞬态初态，再累计所有单元的局部自由度访问数。按活动行登记每个单元的初温覆盖。无覆盖的行取默认温度，每行把同一个绝对温度分配给全部局部自由度。
     *
     * 沿空间的局部到全局映射写入候选初温。同一全局编号被多个单元访问时，要求各值精确相同。随后检查全局编号均有初始值，并逐项比较候选初温和同源规定温度的起点值。冲突诊断尽可能给出定义、活动行或持久节点标签。
     *
     * @par 冲突的判定范围
     *
     * 两个初温覆盖可属于完全不同的活动单元，但连续空间可能把两者映射到同一个顶点自由度。绑定阶段的单元覆盖检查通过后，仍要检查这种跨单元冲突。比较采用实际开尔文值，候选不会对两侧初温做平均。诊断同时说明来源与原网格节点，便于调整覆盖位置或温度。
     *
     * @param[in] bound 绑定的瞬态算例。
     * @param[in] space 与绑定同源的温度空间。
     * @param[in] constraints 由同一绑定和空间生成的起点约束。
     * @param[in] maxAssociations 单元局部自由度访问总量上限。
     * @param[in,out] diagnostics 追加初态缺失、预算、共享温度冲突或覆盖错误。
     * @pre constraints 的来源索引按 bound 的定义数组解释。
     * @return 按全局自由度编号排列的开尔文温度。检查失败时返回 std::nullopt。
     * @throws std::invalid_argument maxAssociations 为零。
     */
    [[nodiscard]] std::optional<std::vector<double>> buildInitialTemperature(const BoundCase& bound,
                                                                             const fem::FiniteElementSpace& space,
                                                                             const DirichletConstraints& constraints,
                                                                             std::size_t maxAssociations,
                                                                             Diagnostics& diagnostics);
    /*!
     * @brief 在已绑定活动域上准备材料、体源、自然边界、规定温度及初温。
     *
     * @details
     * 先检查几何阈值和资源上限，再检查指针、原网格身份、活动行顺序和元型。支持二维 Triangle3 与三维 Tet4 的连续 P1
     * 空间。工厂复用绑定侧拓扑，在展开前核对单元数、全局自由度数、母侧使用数和各类关联访问数。
     *
     * @par 体条件与自然边界
     * 材料保持与活动行一一对应。体源按活动行收集，行内的原定义下标排序去重，再写入偏移数组和索引数组。自然边界保留侧索引、母单元局部侧和同序局部及全局迹自由度，按侧下标、定义下标排序。规定温度与自然条件共用同一侧时报告冲突，多个自然条件只在
     * Add 策略下允许叠加。
     *
     * @par 约束、初值与结果发布
     * 将规定温度归并到唯一自由度。瞬态条件还要求共享自由度的初值一致，并与起点规定温度相符。仅当所有检查通过且没有错误诊断时发布只读对象。调用者可查看失败报告后用修正的数据重新准备。
     *
     * @par 编号与预算
     *
     * 材料、源和自然项分别使用活动行、定义下标和拓扑侧编号。比如第 i 个活动行的源索引区间为 [sourceOffsets()[i],
     * sourceOffsets()[i + 1])，各索引回查绑定定义中的 sources_。自然项使用局部迹序作积分输入，以全局迹序作散入位置。
     *
     * 准备先用关联总访问数限制候选规模，再调用规定温度及初温的独立构建接口。这两个接口各用传入的关联上限检查本次访问。诊断截断后仍会阻止失败候选发布。
     *
     * @param[in] bound 已绑定算例的共享所有权。
     * @param[in] space 同源温度空间的共享所有权。
     * @param[in] options 几何阈值、规模预算和诊断容量。
     * @pre 使用期间保持原网格不变。
     * @return 本次诊断和成功时的完整条件对象。
     * @throws std::invalid_argument 配置维数、阈值或计数不合法。
     * @throws std::logic_error 已绑定的材料行或定义索引违反内部不变量。
     * @see PreparedConditions
     */
    [[nodiscard]] ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase> bound,
                                                               std::shared_ptr<const fem::FiniteElementSpace> space,
                                                               const PreparationOptions& options = {});

    /**
     * @class emberfield::problem::DirichletConstraints
     * @brief 按全局编号保存规定温度、起点值和边界定义来源。
     *
     * @details
     * dofs() 严格升序，temperatures() 与其同长，单位为开尔文。sourceOffsets() 长度为约束数加一，第 i 段为 [offsets[i],
     * offsets[i + 1])，其中的 sourceIndices()
     * 元素引用原边界定义数组。每段非空，来源下标升序去重。空约束保留一个零偏移。
     *
     * 起点温度用于稳态约束或瞬态初值一致性检查。时间推进可沿相同的 DOF
     * 和来源索引重新采样。返回的数组引用由约束对象持有，须在对象有效期内使用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void readConstraintOrigins(const emberfield::problem::BoundCase& bound,
     *                            const emberfield::fem::FiniteElementSpace& space) {
     *     emberfield::problem::Diagnostics diagnostics(100);
     *     const auto fixed = emberfield::problem::buildDirichletConstraints(bound, space, 1000000, diagnostics);
     *     if (!fixed || diagnostics.hasErrors()) {
     *         return;
     *     }
     *
     *     const auto& boundaries = bound.data().definition_.boundaries_;
     *     for (std::size_t i = 0; i < fixed->dofs().size(); ++i) {
     *         const auto dof = fixed->dofs()[i];
     *         const auto kelvin = fixed->temperatures()[i];
     *         const auto firstSource = fixed->sourceOffsets()[i];
     *         const auto& id = boundaries.at(fixed->sourceIndices()[firstSource]).id_;
     *         (void)dof;
     *         (void)kelvin;
     *         (void)id;
     *     }
     * }
     * @endcode
     */
    class DirichletConstraints {
    public:
        /*!
         * @brief 查询升序排列的受约束全局自由度。
         * @return 升序排列的受约束全局自由度。
         */
        [[nodiscard]] const std::vector<fem::DofIndex>& dofs() const noexcept { return dofs_; }

        /*!
         * @brief 查询与 dofs() 逐项对应的起始温度，单位为开尔文。
         * @return 与 dofs() 逐项对应的起始温度，单位为开尔文。
         */
        [[nodiscard]] const std::vector<double>& temperatures() const noexcept { return temperatures_; }

        /*!
         * @brief 查询各约束的来源段偏移。
         * @return 各约束的来源段偏移。
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceOffsets() const noexcept { return sourceOffsets_; }

        /*!
         * @brief 查询按约束分段的边界定义下标。
         * @return 按约束分段的边界定义下标。
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceIndices() const noexcept { return sourceIndices_; }

    private:
        DirichletConstraints() = default; //!< 仅条件工厂候选。
        friend class PreparedConditions;
        friend std::optional<DirichletConstraints> buildDirichletConstraints(const BoundCase& bound,
                                                                             const fem::FiniteElementSpace& space,
                                                                             std::size_t maxAssociations,
                                                                             Diagnostics& diagnostics);
        std::vector<fem::DofIndex> dofs_; //!< 严格递增DOF。
        std::vector<double> temperatures_; //!< 与DOF等长。
        std::vector<std::size_t> sourceOffsets_{0}; //!< 每个DOF来源段。
        std::vector<std::size_t> sourceIndices_; //!< 唯一边界定义索引。
    };

    /**
     * @class emberfield::problem::NaturalBoundaryTerm
     * @brief 描述一条热流或对流定义在一个活动外侧上的迹关联。
     *
     * @details
     * facetIndex() 指定原绑定拓扑中的唯一外侧，use() 给出该侧的母单元和母局部侧号。parentLocalDofs() 和 globalDofs()
     * 采用相同迹顺序，第 j 个局部编号经母单元映射得到第 j 个全局编号。局部积分和组装用同一顺序解释侧矩阵与侧向量。
     *
     * 同一条件覆盖多个侧时，每侧有独立条目。同一侧允许叠加自然项时，条目按不同定义分别保留。外向热流和对流由原定义辨别，母侧和迹编号提供共同的几何映射。
     */
    class NaturalBoundaryTerm {
    public:
        /*!
         * @brief 查询原边界定义下标。
         * @return 原边界定义下标。
         */
        [[nodiscard]] std::size_t definitionIndex() const noexcept { return definitionIndex_; }

        /*!
         * @brief 查询绑定拓扑中的外侧下标。
         * @return 绑定拓扑中的外侧下标。
         */
        [[nodiscard]] std::size_t facetIndex() const noexcept { return facetIndex_; }

        /*!
         * @brief 查询母单元引用和母局部侧号。
         * @return 母单元引用和母局部侧号。
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 查询迹自由度在母单元中的局部编号。
         * @return 迹自由度在母单元中的局部编号。
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 查询与 parentLocalDofs() 同序的全局编号。
         * @return 与 parentLocalDofs() 同序的全局编号。
         */
        [[nodiscard]] const std::vector<fem::DofIndex>& globalDofs() const noexcept { return globalDofs_; }

    private:
        NaturalBoundaryTerm() = default; //!< 仅条件工厂候选。
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase> bound,
                                                            std::shared_ptr<const fem::FiniteElementSpace> space,
                                                            const PreparationOptions& options);
        std::size_t definitionIndex_{}; //!< 定义行。
        std::size_t facetIndex_{}; //!< 外侧行。
        mesh::FacetUse use_; //!< 母单元侧。
        std::vector<std::size_t> parentLocalDofs_; //!< 侧到母局部顺序。
        std::vector<fem::DofIndex> globalDofs_; //!< 全局侧顺序。
    };

    /**
     * @class emberfield::problem::PreparedConditions
     * @brief 持有同一活动温度空间上的全部热物理关联。
     *
     * @details
     * 对象共享绑定及空间，拥有材料行、压缩体源关联、自然项、规定温度和可选初值。各数组有明确索引域。材料及体源偏移使用活动行，自然项引用绑定侧和定义，初温向量则直接按全局自由度编号访问。源行允许为空，此时相邻偏移相等。
     *
     * 自然项保留母元迹编号以便局部积分和全局散入共用。规定温度仍位于全空间中。只有瞬态具有初值，且其受约束槽与起点规定温度逐项相同。工厂发布的共享对象保持只读，后续组件应复用其中的来源和编号。
     *
     * @par 读取与复用
     *
     * 体积分按活动行从材料表取样，并遍历该行的源索引段。边界积分按自然项查找侧几何以及相应物理场，瞬态组装可保持这些关系并只替换时刻样本。规定温度的来源段和源项的行段分别属于不同的表，二者的偏移和定义索引应成对使用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void inspectPreparedConditions(const emberfield::problem::CaseDefinition& definition,
     *                                std::shared_ptr<const emberfield::mesh::Mesh> mesh) {
     *     using namespace emberfield::problem;
     *     const auto binding = bindCase(definition, mesh);
     *     if (!binding.bound_) {
     *         return;
     *     }
     *
     *     const auto numbered = buildTemperatureSpace(*binding.bound_);
     *     if (!numbered.space_) {
     *         return;
     *     }
     *
     *     const auto result = prepareConditions(binding.bound_, numbered.space_);
     *     if (!result.ok()) {
     *         return;
     *     }
     *
     *     const auto& conditions = *result.conditions();
     *     const auto& material = definition.materials_.at(conditions.materialIndices().front());
     *     const auto firstCellSourceCount = conditions.sourceOffsets()[1] - conditions.sourceOffsets()[0];
     *     if (conditions.initialTemperature()) {
     *         const auto firstDofTemperature = conditions.initialTemperature()->front();
     *         (void)firstDofTemperature;
     *     }
     *     (void)material;
     *     (void)firstCellSourceCount;
     * }
     * @endcode
     */
    class PreparedConditions {
    public:
        /*!
         * @brief 查询原绑定的共享指针。
         * @return 原绑定的共享指针。
         */
        [[nodiscard]] const std::shared_ptr<const BoundCase>& bound() const noexcept { return bound_; }

        /*!
         * @brief 查询全温度空间的共享指针。
         * @return 全温度空间的共享指针。
         */
        [[nodiscard]] const std::shared_ptr<const fem::FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 查询与活动行一一对应的材料定义下标。
         * @return 与活动行一一对应的材料定义下标。
         */
        [[nodiscard]] const std::vector<std::size_t>& materialIndices() const noexcept { return materialIndices_; }

        /*!
         * @brief 查询各活动行的体源索引段偏移。
         * @return 各活动行的体源索引段偏移。
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceOffsets() const noexcept { return sourceOffsets_; }

        /*!
         * @brief 查询按活动行分段的体源定义下标。
         * @return 按活动行分段的体源定义下标。
         */
        [[nodiscard]] const std::vector<std::size_t>& sourceIndices() const noexcept { return sourceIndices_; }

        /*!
         * @brief 查询按外侧和定义下标排序的自然积分项。
         * @return 按外侧和定义下标排序的自然积分项。
         */
        [[nodiscard]] const std::vector<NaturalBoundaryTerm>& naturalTerms() const noexcept { return naturalTerms_; }

        /*!
         * @brief 查询全局规定温度与来源表。
         * @return 全局规定温度与来源表。
         */
        [[nodiscard]] const DirichletConstraints& constraints() const noexcept { return constraints_; }

        /*!
         * @brief 查询按全局自由度排列的瞬态初温，稳态为空。
         * @return 按全局自由度排列的瞬态初温，稳态为空。
         */
        [[nodiscard]] const std::optional<std::vector<double>>& initialTemperature() const noexcept {
            return initialTemperature_;
        }

    private:
        PreparedConditions() = default; //!< 仅工厂候选。
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase> bound,
                                                            std::shared_ptr<const fem::FiniteElementSpace> space,
                                                            const PreparationOptions& options);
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
     * @brief 返回条件准备候选与限额内保存的诊断。
     *
     * @details
     * 先调用 ok()
     * 再读取条件对象。发生数据或预算错误时可读取诊断定位问题。警告允许与成功条件对象共存，截断报告仍记录错误状态。
     */
    class ConditionPreparationResult {
    public:
        /*!
         * @brief 初始化未发布结果与限长诊断。
         * @param[in] limit 大于零的诊断容量。
         */
        explicit ConditionPreparationResult(std::size_t limit) : diagnostics_(limit) {}

        /*!
         * @brief 查询条件对象的共享指针，准备失败时为空。
         * @return 条件对象的共享指针，准备失败时为空。
         */
        [[nodiscard]] const std::shared_ptr<const PreparedConditions>& conditions() const noexcept {
            return conditions_;
        }

        /*!
         * @brief 查询本次准备诊断。
         * @return 本次准备诊断。
         */
        [[nodiscard]] const Diagnostics& diagnostics() const noexcept { return diagnostics_; }

        /*!
         * @brief 判断是否已发布条件对象且没有错误诊断。
         * @return 成功时为 true。
         */
        [[nodiscard]] bool ok() const noexcept { return conditions_ && !diagnostics_.hasErrors(); }

    private:
        friend ConditionPreparationResult prepareConditions(std::shared_ptr<const BoundCase> bound,
                                                            std::shared_ptr<const fem::FiniteElementSpace> space,
                                                            const PreparationOptions& options);
        std::shared_ptr<const PreparedConditions> conditions_; //!< 仅全成功非空。
        Diagnostics diagnostics_; //!< 限长诊断。
    };
} // namespace emberfield::problem
