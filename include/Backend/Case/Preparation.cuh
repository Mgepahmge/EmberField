/**
 * @file include/Backend/Case/Preparation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 联合准备热几何与物理条件，并提供 CPU 局部积分入口。
 *
 * @details
 * 联合工厂复用绑定的侧拓扑和原温度空间，分别报告几何、积分规则目录和物理条件的准备状态。体单元积分与自然侧积分借用成功对象，并可接收同一对象的时变参数快照。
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
     * @brief 联合准备同一温度空间上的仿射几何和热物理条件。
     *
     * @details
     * 验证选项后检查输入指针、网格对象身份、活动行顺序、分析维数和连续 P1
     * 元型。超出单元或全局自由度预算时提前返回。
     *
     * @par 材料路径分派
     * 预检通过后，沿活动行对应的材料索引检查导热系数。瞬态还检查实际采用的热容表示，
     * 稳态仅使用导热率，两种分析均继续准备几何、积分规则和条件。
     * 显式分段、仍需执行的材料公式和显式有效温区会启用 Picard。成功结果保存分派，供 CaseSession
     * 选择入口。变物性算例请求 heatFlux 或 storedEnergy 时，预检报告
     * VARIABLE_MATERIAL_OUTPUT_UNAVAILABLE，调用方可以调整输出配置后重新准备。
     *
     * @par 几何与条件准备
     * 几何阶段共享原空间及绑定的活动侧拓扑，按定义缩放为米制坐标，并检查仿射映射的数值质量。
     * 几何求值失败转换为诊断，能定位时附原网格单元标签。
     *
     * 即使几何求值失败，仍核对固定二次体、侧积分规则目录并尝试准备条件。积分兼容阶段只核对规则精度，具体单元与侧的积分在局部积分或组装时进行。条件阶段检查材料、源、自然侧、规定温度及适用的瞬态初值。
     *
     * 成功对象持有几何及条件，两者使用同一空间。只在几何和条件均成功且聚合诊断无错误时发布。调用方可查询三个阶段状态，区分提前退出与进入阶段后的失败。
     *
     * @par 阶段状态的使用
     *
     * 预检失败时各阶段保持
     * NotRun。几何求值失败后仍尝试条件检查，以便一次取得独立的几何和边界问题。几何阈值影响具体单元是否可用于积分，固定二次目录检查只确认选用规则可满足最低多项式精度。调用方可将
     * stage() 与带单元标签的诊断合用，再核对 ok() 后取得对象。
     *
     * @param[in] bound 原绑定对象的共享所有权。
     * @param[in] space 与绑定共享原网格、活动顺序和离散方式的温度空间。
     * @param[in] options 几何质量阈值、展开预算和诊断容量。
     * @pre 使用期间保持原网格不变。
     * @return 本次阶段状态、诊断及成功时的联合上下文。
     * @throws std::invalid_argument 准备选项无效。
     * @throws std::logic_error 固定二次积分规则目录失效或准备数据违反内部不变量。
     */
    [[nodiscard]] PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase> bound,
                                                       std::shared_ptr<const fem::FiniteElementSpace> space,
                                                       const PreparationOptions& options = {});
    /*!
     * @brief 对指定活动行积分导热刚度、瞬态容量与体源载荷。
     *
     * @details
     * 先检查可选快照是否来自同一个准备对象，再构造该活动行的二次物理积分表。
     * 沿材料映射读取直接给定或已折叠的导热系数，将该单元内各积分点填为相同数值，再形成局部刚度。
     * 瞬态还读取体积热容，或计算常量密度与比热的乘积，生成一致容量矩阵。
     * 二维各贡献乘以算例厚度，三维采用单位尺度。
     *
     * 沿该活动行的体源索引段逐项采样、积分和受检累加。快照按原源定义下标提供时刻值。无快照时，逐个读取该行的常量源。没有源的行仍返回与局部自由度数等长的零载荷。结果按母单元的局部自由度排列，调用方可使用同一行的全局映射进一步组装。
     *
     * @par 结果布局及物理尺度
     *
     * 导热项用物理梯度积分，容量与体源用形函数值积分。二维按已缩放的面积乘米制厚度，三维直接按体积尺度。局部导热矩阵与一致容量矩阵采用相同的行列顺序，源载荷与该行的局部自由度逐一对应。各源依原定义索引累加以保留来源顺序。
     *
     * @param[in] prepared 借用的联合准备对象。
     * @param[in] cellRow 零基活动行索引。
     * @param[in] state 可选时刻快照，须由引用 prepared 本体的计划生成。
     * @return 拥有导热矩阵、可选容量矩阵及总载荷的局部结果。
     * @throws std::invalid_argument 快照来源错配，或缺少该行时变源所需的快照。
     * @throws std::out_of_range 活动行越界。
     * @throws fem::EvaluationError 几何、积分或体热容求值失效。
     * @see PreparedThermalCase
     */
    [[nodiscard]] ThermalCellTerms evaluateCellTerms(const PreparedThermalCase& prepared, std::size_t cellRow,
                                                     const EvaluatedThermalState* state = nullptr);
    /*!
     * @brief 积分一条自然边界在一个活动外侧上的局部贡献。
     *
     * @details
     * 核对可选快照身份，按自然项索引取出侧关联，再构建二次侧积分表。积分表的母单元、母局部侧号与迹编号顺序须与条件关联相同。二维使用算例厚度缩放，三维采用单位尺度。
     *
     * 热流定义取外向热流密度，返回带负号的载荷向量。对流定义以传热系数形成侧矩阵，并以传热系数与环境温度形成配套载荷。快照按原边界定义下标提供值。省略快照时，本项所需的各个场都须为常量。结果沿关联的迹自由度排列，调用方可据
     * globalDofs() 解释全局写入位置。
     *
     * @par 侧项的写入位置
     *
     * 对流矩阵和载荷沿同一迹序。调用方可用自然项的 globalDofs()
     * 配对两者的写入位置。外向热流的正值对应流出域的功率，返回载荷据此使用负号。规定温度由约束表和线性系统工厂处理。
     *
     * @param[in] prepared 借用的联合准备对象。
     * @param[in] naturalTermIndex PreparedConditions::naturalTerms() 中的零基索引。
     * @param[in] state 可选时刻快照，须由引用 prepared 本体的计划生成。
     * @return 热流载荷向量或对流矩阵及载荷。
     * @throws std::invalid_argument 快照来源错配，或缺少该项时变参数所需的快照。
     * @throws std::out_of_range 自然项索引越界。
     * @throws std::logic_error 积分表的母侧或迹顺序与关联不符，或自然项意外指向规定温度。
     * @throws fem::EvaluationError 侧几何或积分求值失效。
     *
     * @par 使用示例
     *
     * 已取得联合准备对象与有效自然项索引。对于该项包含时变参数的算例，传入同源快照。
     * @code{.cpp}
     * std::vector<double> boundaryLoadEntries(const emberfield::problem::PreparedThermalCase& prepared,
     *                                         std::size_t index,
     *                                         const emberfield::problem::EvaluatedThermalState* state) {
     *     using emberfield::thermal::LocalVector;
     *     using emberfield::thermal::ConvectionContribution;
     *     const auto term = emberfield::problem::evaluateBoundaryTerm(prepared, index, state);
     *     if (const auto* outwardFlux = std::get_if<LocalVector>(&term)) {
     *         return outwardFlux->entries();
     *     }
     *
     *     const auto& convection = std::get<ConvectionContribution>(term);
     *     return convection.load().entries();
     * }
     * @endcode
     */
    [[nodiscard]] std::variant<thermal::LocalVector, thermal::ConvectionContribution>
    evaluateBoundaryTerm(const PreparedThermalCase& prepared, std::size_t naturalTermIndex,
                         const EvaluatedThermalState* state = nullptr);

    /**
     * @class emberfield::problem::PreparedThermalCase
     * @brief 共同持有原活动域上的仿射几何和热物理关联。
     *
     * @details
     * geometry() 与 conditions()
     * 共享同一份温度空间及其局部顺序，通过条件对象保有绑定和定义。几何描述已缩放的物理单元与侧。条件描述相同活动行上的材料、体源和边界。调用者可以从联合对象读取单元或侧的局部贡献，或复用同一对象创建组装计划。
     *
     * 工厂以共享只读指针发布完整上下文。局部时变积分要求快照的计划引用该对象本身。修改网格、活动域、离散设置或条件后，从新输入重新构建绑定、空间和准备对象。
     *
     * @par 同源工厂
     *
     * 单独得到的几何和条件可以各有自己的生命周期。联合结果从同一次准备中取得两者，供符号组装、时变演化和后处理共享。独立取样可按活动行读取体项，按自然项序号读取边界贡献。后续工厂可据指针身份确认上述对象仍来自同一活动域。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::optional<double> firstConductivityEntry(
     *     const emberfield::problem::CaseDefinition& definition,
     *     const std::shared_ptr<const emberfield::mesh::Mesh>& mesh) {
     *     using namespace emberfield::problem;
     *     const auto binding = bindCase(definition, mesh);
     *     if (!binding.bound_) {
     *         return std::nullopt;
     *     }
     *
     *     const auto numbered = buildTemperatureSpace(*binding.bound_);
     *     if (!numbered.space_) {
     *         return std::nullopt;
     *     }
     *
     *     const auto result = prepareThermalCase(binding.bound_, numbered.space_);
     *     if (!result.ok()) {
     *         return std::nullopt;
     *     }
     *
     *     // 此路径用于首个活动单元的体源均为常量的算例。
     *     const auto terms = evaluateCellTerms(*result.prepared(), 0);
     *     return terms.conductivity().entries().front();
     * }
     * @endcode
     */
    class PreparedThermalCase {
    public:
        /*!
         * @brief 查询联合准备的仿射几何对象。
         * @return 联合准备的仿射几何对象。
         */
        [[nodiscard]] const std::shared_ptr<const fem::PreparedGeometry>& geometry() const noexcept {
            return geometry_;
        }

        /*!
         * @brief 查询联合准备的物理条件对象。
         * @return 联合准备的物理条件对象。
         */
        [[nodiscard]] const std::shared_ptr<const PreparedConditions>& conditions() const noexcept {
            return conditions_;
        }

        /*!
         * @brief 查询几何与条件共用的温度空间。
         * @return 几何与条件共用的温度空间。
         */
        [[nodiscard]] const std::shared_ptr<const fem::FiniteElementSpace>& space() const noexcept {
            return geometry_->space();
        }

        /*!
         * @brief 查询条件对象所持有的原绑定。
         * @return 条件对象所持有的原绑定。
         */
        [[nodiscard]] const std::shared_ptr<const BoundCase>& bound() const noexcept { return conditions_->bound(); }

        /*!
         * @brief 查询本次分析是否要求对活动材料执行候选物性取样。
         * @return 参与分析的导热率或实际采用的热容触发 Picard 时为 true。该值由准备工厂确定。
         */
        [[nodiscard]] bool needsPicard() const noexcept { return needsPicard_; }

    private:
        friend PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase> bound,
                                                    std::shared_ptr<const fem::FiniteElementSpace> space,
                                                    const PreparationOptions& options);
        PreparedThermalCase() = default; //!< 仅联合工厂候选。
        std::shared_ptr<const fem::PreparedGeometry> geometry_; //!< 同一空间上的几何。
        std::shared_ptr<const PreparedConditions> conditions_; //!< 同一空间上的物理关联。
        bool needsPicard_{}; //!< 本次分析使用的活动材料需要候选取样。
    };

    /**
     * @class emberfield::problem::PreparationResult
     * @brief 保存联合准备的阶段结论、诊断和完整上下文。
     *
     * @details
     * 阶段数组按 PreparationStage 的枚举顺序保存。输入预检失败时各阶段仍为 NotRun。几何求值失败时标记 Geometry 为
     * Failed，随后可继续取得规则目录和条件阶段的结论。ok() 要求三个阶段通过、成功对象存在且没有错误诊断。
     */
    class PreparationResult {
    public:
        /*!
         * @brief 初始化限长诊断并将各阶段置为 NotRun。
         * @param[in] limit 大于零的诊断容量。
         */
        explicit PreparationResult(std::size_t limit) : diagnostics_(limit) {}

        /*!
         * @brief 查询准备对象的共享指针，准备失败时为空。
         * @return 准备对象的共享指针，准备失败时为空。
         */
        [[nodiscard]] const std::shared_ptr<const PreparedThermalCase>& prepared() const noexcept { return prepared_; }

        /*!
         * @brief 查询本次联合准备诊断。
         * @return 本次联合准备诊断。
         */
        [[nodiscard]] const Diagnostics& diagnostics() const noexcept { return diagnostics_; }

        /*!
         * @brief 查询按 PreparationStage 枚举顺序排列的阶段状态。
         * @return 按 PreparationStage 枚举顺序排列的阶段状态。
         */
        [[nodiscard]] const std::array<StageStatus, 3>& stages() const noexcept { return stages_; }

        /*!
         * @brief 查询指定准备阶段的执行结论。
         * @param[in] value 对应阶段的枚举值。
         * @return 阶段尚未运行、通过或失败的状态。
         * @throws std::out_of_range 枚举值超出阶段数组范围。
         */
        [[nodiscard]] StageStatus stage(PreparationStage value) const {
            return stages_.at(static_cast<std::size_t>(value));
        }

        /*!
         * @brief 判断三个阶段是否通过且已发布无错误的准备对象。
         * @return 成功时为 true。
         */
        [[nodiscard]] bool ok() const noexcept {
            return prepared_ && !diagnostics_.hasErrors() && stages_[0] == StageStatus::Passed &&
                stages_[1] == StageStatus::Passed && stages_[2] == StageStatus::Passed;
        }

    private:
        friend PreparationResult prepareThermalCase(std::shared_ptr<const BoundCase> bound,
                                                    std::shared_ptr<const fem::FiniteElementSpace> space,
                                                    const PreparationOptions& options);
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 全通过才非空。
        Diagnostics diagnostics_; //!< 限长且保留失败标志。
        std::array<StageStatus, 3> stages_{StageStatus::NotRun, StageStatus::NotRun,
                                           StageStatus::NotRun}; //!< 阶段状态。
    };

    /**
     * @class emberfield::problem::ThermalCellTerms
     * @brief 拥有同一活动单元上沿母元局部顺序排列的体积分结果。
     *
     * @details
     * conductivity() 给出局部导热矩阵，capacity() 仅在瞬态包含一致容量矩阵，load()
     * 给出该单元所有体源的载荷和。cellRow()
     * 供调用方查找同一准备空间的局部到全局映射。局部数组由结果对象持有，可以在本次积分的工作表销毁后继续读取。
     *
     * 将导热与容量写入全局矩阵时，用 cellRow()
     * 找到其自由度表。局部方阵以该表解释行列，局部源向量以同一表解释分量。体积分不包含自然项，后续完整算子还要沿自然侧关联散入热流和对流贡献。
     */
    class ThermalCellTerms {
    public:
        /*!
         * @brief 查询局部贡献对应的活动单元行。
         * @return 局部贡献对应的活动单元行。
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }

        /*!
         * @brief 查询母单元局部顺序下的导热矩阵。
         * @return 母单元局部顺序下的导热矩阵。
         */
        [[nodiscard]] const thermal::LocalMatrix& conductivity() const noexcept { return conductivity_; }

        /*!
         * @brief 查询母单元一致容量矩阵，稳态为空。
         * @return 母单元一致容量矩阵，稳态为空。
         */
        [[nodiscard]] const std::optional<thermal::LocalMatrix>& capacity() const noexcept { return capacity_; }

        /*!
         * @brief 查询同一母单元的总源载荷。
         * @return 同一母单元的总源载荷。
         */
        [[nodiscard]] const thermal::LocalVector& load() const noexcept { return load_; }

    private:
        friend ThermalCellTerms evaluateCellTerms(const PreparedThermalCase& prepared, std::size_t cellRow,
                                                  const EvaluatedThermalState* state);

        /*!
         * @brief 接收同一母元及局部顺序的体积分结果。
         * @param[in] row 来源活动行。
         * @param[in] k 导热刚度矩阵。
         * @param[in] m 瞬态一致容量矩阵，稳态为空。
         * @param[in] f 按母元局部编号排列的总源载荷。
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
