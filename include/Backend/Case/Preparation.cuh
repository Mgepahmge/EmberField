/**
 * @file include/Backend/Case/Preparation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 联合准备有限元热几何和物理条件。
 *
 * @details
 * 工厂校验绑定与空间的身份，并分别准备仿射几何和热条件。阶段状态与诊断保留各自的执行结论，只有需要的阶段均成功才返回完整上下文。
 *
 * CPU
 * 局部热积分入口借用该上下文和可选时变参数快照，产出体导热、容量、体源及侧边界贡献。局部结果与全局系统通过组装计划连接。
 */
#pragma once
#include <Backend/Case/Conditions.cuh>
#include <Backend/Thermal/ElementOperations.cuh>
namespace emberfield::problem {
    class EvaluatedThermalState;
    /**
     * @enum PreparationStage
     * @brief 本次准备的独立阶段，不等同完整执行能力。
     */
    enum class PreparationStage {
        Geometry, //!< 构建几何。
        IntegrationCompatibility, //!< 验证积分与几何的兼容性。
        Conditions //!< 准备条件及初始状态。
    };
    /**
     * @enum StageStatus
     * @brief 某阶段未执行、通过或失败。
     */
    enum class StageStatus {
        NotRun, //!< 尚未进入阶段。
        Passed, //!< 阶段通过。
        Failed //!< 阶段失败。
    };
    class PreparationResult;
    class PreparedThermalCase;
    class ThermalCellTerms;
    /*!
     * @brief 联合准备同一活动域上的热单元几何及物理条件。
     *
     * @details
     * 先检查共享绑定、空间身份以及配置预算，然后分别准备仿射几何和条件。几何失败仍允许收集独立的条件错误。条件给出材料、源、自然边界、规定温度及适用的瞬态初态。
     *
     * 只有要求的阶段都完成且无错误时发布只读联合对象。返回值保留各阶段状态与诊断，便于调用方调整选项、输入或活动域后重新准备。
     * @param[in] bound 绑定。
     * @param[in] space 精确同源空间。
     * @param[in] options 策略。
     * @pre 原始Mesh不经别名修改。
     * @return 本次阶段结果与完整准备对象；不生成A,b。
     * @throws std::invalid_argument 非法策略；系统异常传播。
     *
     * @code{.cpp}
     * const auto prepared = prepareThermalCase(bound, space);
     * if (prepared.ok()) {
     *     auto plan = buildThermalAssemblyPlan(prepared.prepared());
     * }
     * @endcode
     */
    [[nodiscard]] PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase> bound,
                                                       std::shared_ptr<const fem::FiniteElementSpace> space,
                                                       const PreparationOptions& options = {});
    /*!
     * @brief 在一个活动单元上形成导热、容量和体源局部项。
     *
     * @details
     * 取得二阶物理积分表并读取该行的材料。从采样导热系数形成 K；瞬态路径再形成一致容量
     * M。每个体源先独立按表积分，然后按来源顺序并入局部载荷。
     *
     * 所有项沿母元局部编号排列，输入时变状态必须来自这一准备上下文。结果按值持有，后续可以按符号映射写到全局对象。
     * @param[in] prepared 联合对象。
     * @param[in] cellRow 活动行。
     * @param[in] state 同源时刻快照；空值只接受常量体源。
     * @pre 来源不变。
     * @return K、瞬态M及合计体源；数值失败EvaluationError，越界out_of_range。
     *
     * @code{.cpp}
     * auto t = evaluateCellTerms(prepared, 0);
     * @endcode
     */
    [[nodiscard]] ThermalCellTerms evaluateCellTerms(const PreparedThermalCase& prepared, std::size_t cellRow,
                                                     const EvaluatedThermalState* state = nullptr);
    /*!
     * @brief 计算一个已准备自然边界与其外侧的局部贡献。
     *
     * @details
     * 取得同源外侧积分表，并核对母元、侧号和迹顺序与条件关联一致。外向热流返回局部向量；对流同时返回 H
     * 和含环境温度的载荷，数值可来自合法的时变快照。
     *
     * 调用方按返回变体解释结果并依据自然项模板组装。自然项顺序和体单元模板由准备计划固定。
     * @param[in] prepared 联合对象。
     * @param[in] naturalTermIndex 自然关联行。
     * @param[in] state 同源时刻快照；空值只接受常量自然条件。
     * @pre 来源不变。
     * @return 通量向量或对流组合，数值失败EvaluationError，越界out_of_range。
     *
     * @code{.cpp}
     * auto t = evaluateBoundaryTerm(prepared, 0);
     * @endcode
     */
    [[nodiscard]] std::variant<thermal::LocalVector, thermal::ConvectionContribution>
    evaluateBoundaryTerm(const PreparedThermalCase& prepared, std::size_t naturalTermIndex,
                         const EvaluatedThermalState* state = nullptr);
    /**
     * @class emberfield::problem::PreparedThermalCase
     * @brief 组合拥有完整的仿射几何和物理条件。
     *
     * @details
     * 结果来自同一次联合准备，几何和条件共享活动空间、本体网格及其局部顺序。局部积分可借用该对象查询特定体或侧条目，组装计划用同一来源整理全局模板。
     *
     * 对象以共享只读形式保存。调用者可将它交给多个计划；更改网格、条件或空间后重新准备。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto result = prepareThermalCase(bound, space);
     * if (result.ok()) {
     *     auto plan = buildThermalAssemblyPlan(result.prepared());
     * }
     * @endcode
     */
    class PreparedThermalCase {
    public:
        /*!
         * @brief 几何准备；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.geometry();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const fem::PreparedGeometry>& geometry() const noexcept {
            return geometry_;
        }
        /*!
         * @brief 条件准备；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.conditions();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const PreparedConditions>& conditions() const noexcept {
            return conditions_;
        }
        /*!
         * @brief 唯一空间；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.space();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const fem::FiniteElementSpace>& space() const noexcept {
            return geometry_->space();
        }
        /*!
         * @brief 绑定定义；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.bound();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const BoundCase>& bound() const noexcept { return conditions_->bound(); }

    private:
        friend PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase>,
                                                    std::shared_ptr<const fem::FiniteElementSpace>,
                                                    const PreparationOptions&);
        PreparedThermalCase() = default; //!< 仅联合工厂候选。
        std::shared_ptr<const fem::PreparedGeometry> geometry_; //!< 同一空间上的几何。
        std::shared_ptr<const PreparedConditions> conditions_; //!< 同一空间上的物理关联。
    };
    /**
     * @class emberfield::problem::PreparationResult
     * @brief 保存本次阶段结论，不修改BoundCase旧pending。
     * @code{.cpp}
     * // bound 和 space 是同一算例完成绑定及编号后取得的共享对象。
     * const auto result = prepareThermalCase(bound, space);
     * if (!result.ok()) {
     *     const auto& diagnostics = result.diagnostics();
     *     // 根据诊断定位准备失败的阶段与输入。
     *     return;
     * }
     *
     * const auto prepared = result.prepared();
     * const auto& geometry = prepared->geometry();
     * // 后续积分继续借用 prepared 持有的几何和条件。
     * @endcode
     */
    class PreparationResult {
    public:
        /*!
         * @brief 初始化诊断预算。
         * @param[in] limit 正预算。
         * @pre limit>0。
         * @note 无返回值。
         * @code{.cpp}
         * PreparationResult r(100);
         * @endcode
         */
        explicit PreparationResult(std::size_t limit) : diagnostics_(limit) {}
        /*!
         * @brief 完整联合对象；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.prepared();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const PreparedThermalCase>& prepared() const noexcept { return prepared_; }
        /*!
         * @brief 本次诊断；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.diagnostics();
         * @endcode
         */
        [[nodiscard]] const Diagnostics& diagnostics() const noexcept { return diagnostics_; }
        /*!
         * @brief 各阶段状态；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.stages();
         * @endcode
         */
        [[nodiscard]] const std::array<StageStatus, 3>& stages() const noexcept { return stages_; }

        /*!
         * @brief 查询阶段。
         *
         * @param[in] value 阶段枚举。
         *
         * @pre 无。
         * @return 结论，非法枚举out_of_range。
         *
         * @code{.cpp}
         * auto status = r.stage(PreparationStage::Geometry);
         * @endcode
         */
        [[nodiscard]] StageStatus stage(PreparationStage value) const {
            return stages_.at(static_cast<std::size_t>(value));
        }
        /*!
         * @brief 判断当前准备是否成功；无参数无额外前提。
         * @return 三阶段全部通过且有成功对象无错误。
         * @code{.cpp}
         * if (r.ok()) {
         *     use(r.prepared());
         * }
         * @endcode
         */
        [[nodiscard]] bool ok() const noexcept {
            return prepared_ && !diagnostics_.hasErrors() && stages_[0] == StageStatus::Passed &&
                stages_[1] == StageStatus::Passed && stages_[2] == StageStatus::Passed;
        }

    private:
        friend PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase>,
                                                    std::shared_ptr<const fem::FiniteElementSpace>,
                                                    const PreparationOptions&);
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 全通过才非空。
        Diagnostics diagnostics_; //!< 限长且保留失败标志。
        std::array<StageStatus, 3> stages_{StageStatus::NotRun, StageStatus::NotRun,
                                           StageStatus::NotRun}; //!< 阶段状态。
    };
    /**
     * @class emberfield::problem::ThermalCellTerms
     * @brief 同一个体单元的物理贡献组合，不包含自然侧项。
     * @code{.cpp}
     * auto t = evaluateCellTerms(p, 0);
     * @endcode
     */
    class ThermalCellTerms {
    public:
        /*!
         * @brief 来源活动行；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.cellRow();
         * @endcode
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }
        /*!
         * @brief 导热K；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.conductivity();
         * @endcode
         */
        [[nodiscard]] const thermal::LocalMatrix& conductivity() const noexcept { return conductivity_; }
        /*!
         * @brief 瞬态一致容量M；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.capacity();
         * @endcode
         */
        [[nodiscard]] const std::optional<thermal::LocalMatrix>& capacity() const noexcept { return capacity_; }
        /*!
         * @brief 合计体源载荷；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.load();
         * @endcode
         */
        [[nodiscard]] const thermal::LocalVector& load() const noexcept { return load_; }

    private:
        friend ThermalCellTerms evaluateCellTerms(const PreparedThermalCase&, std::size_t,
                                                  const EvaluatedThermalState*);
        /*!
         * @brief 组合本单元的独立项。
         * @param[in] row 活动行。
         * @param[in] k 导热。
         * @param[in] m 可选容量。
         * @param[in] f 体源合计。
         * @pre 同序同尺寸。
         * @note 无返回值。
         * @code{.cpp}
         * ThermalCellTerms t(row, k, m, f);
         * @endcode
         */
        ThermalCellTerms(std::size_t row, thermal::LocalMatrix k, std::optional<thermal::LocalMatrix> m,
                         thermal::LocalVector f) :
            cellRow_(row), conductivity_(std::move(k)), capacity_(std::move(m)), load_(std::move(f)) {}
        std::size_t cellRow_; //!< 来源行。
        thermal::LocalMatrix conductivity_; //!< K。
        std::optional<thermal::LocalMatrix> capacity_; //!< 瞬态M。
        thermal::LocalVector load_; //!< 合计体源。
    };
} // namespace emberfield::problem
