/**
 * @file include/Core/DataStructure/Case/Definition.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义内存热传导算例与物理输入值。
 *
 * @details 类型表达材料、区域、场、边界、初态、时间推进及输出选项。数值使用 SI 和绝对温度
 * K，各字段的联合约束由算例验证及绑定阶段建立。
 */
#pragma once
#include <Core/DataStructure/Case/Diagnostics.cuh>
#include <Core/DataStructure/Case/ScalarField.cuh>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

/**
 * @brief 提供类型化物理模型；数值统一使用SI与绝对温度K。
 */
namespace emberfield::problem {
    /**
     * @enum RegionKind
     * @brief 选择器运算。
     */
    enum class RegionKind {
        PhysicalGroup, //!< 按物理组选择区域。
        Union, //!< 取子区域并集。
        Intersection, //!< 取子区域交集。
        Difference //!< 从基区域扣除指定区域。
    };
    /**
     * @struct emberfield::problem::RegionSelector
     * @brief 引用物理组或递归集合，差集operands依次为base与remove。
     * @code
     * RegionSelector r; r.dimension_=2; r.tag_=11;
     * @endcode
     */
    struct RegionSelector {
        RegionKind kind_{RegionKind::PhysicalGroup}; //!< 运算类型。
        int dimension_{-1}; //!< 物理组维数；集合节点使用-1，由子树确定。
        std::optional<std::int64_t> tag_; //!< 物理标签；与name互斥。
        std::optional<std::string> name_; //!< 物理组名称。
        std::vector<RegionSelector> operands_; //!< 并交非空，差集恰两个，叶节点为空。
    };
    /**
     * @enum AnalysisType
     * @brief 稳态与瞬态分析。
     */
    enum class AnalysisType {
        Steady, //!< 执行稳态分析。
        Transient //!< 按时间步执行瞬态分析。
    };
    /**
     * @enum SpaceModel
     * @brief 第一版支持的物理空间模型。
     */
    enum class SpaceModel {
        Planar2d, //!< 二维平面热模型。
        Solid3d //!< 三维实体热模型。
    };
    /**
     * @struct emberfield::problem::Analysis
     * @brief 物理分析定义，不包含离散空间和求解器。
     * @code
     * Analysis a; a.thickness_=0.01;
     * @endcode
     */
    struct Analysis {
        AnalysisType type_{AnalysisType::Steady}; //!< 时间类型。
        SpaceModel space_{SpaceModel::Planar2d}; //!< 空间模型。
        RegionSelector domain_; //!< 非空活动域。
        std::optional<double> thickness_; //!< 二维厚度，米；三维禁止。
        double geometryTolerance_{1e-12}; //!< XY平面检查容差，米。
    };
    /**
     * @struct emberfield::problem::Material
     * @brief 可复用常系数材料；热容量的两种表示互斥。
     * @code
     * Material m; m.id_="steel"; m.conductivity_=ConstantScalar{15};
     * @endcode
     */
    struct Material {
        std::string id_; //!< 材料唯一id。
        std::string displayName_; //!< 可选显示名。
        ScalarField conductivity_{ConstantScalar{0}}; //!< 导热率W/(m K)，严格正。
        std::optional<ScalarField> density_; //!< 密度kg/m³。
        std::optional<ScalarField> specificHeat_; //!< 比热J/(kg K)。
        std::optional<ScalarField> volumetricHeatCapacity_; //!< 体热容J/(m³ K)。
    };
    /**
     * @struct emberfield::problem::MaterialAssignment
     * @brief 独立的材料分配，禁止重叠与缺失。
     * @code
     * MaterialAssignment a; a.id_="body"; a.material_="steel";
     * @endcode
     */
    struct MaterialAssignment {
        std::string id_; //!< 分配唯一id。
        RegionSelector region_; //!< 活动域内区域。
        std::string material_; //!< 材料id。
    };
    /**
     * @struct emberfield::problem::VolumeSource
     * @brief 体积热源，多条源在交叠区域相加。
     * @code
     * VolumeSource s; s.value_=ConstantScalar{100};
     * @endcode
     */
    struct VolumeSource {
        std::string id_; //!< 源唯一id。
        RegionSelector region_; //!< 作用域。
        ScalarField value_{ConstantScalar{0}}; //!< 发热率W/m³，可正可负。
    };
    /**
     * @struct emberfield::problem::TemperatureBoundary
     * @brief 已知温度边界参数。
     * @code
     * TemperatureBoundary b{ConstantScalar{300}};
     * @endcode
     */
    struct TemperatureBoundary {
        ScalarField temperature_{ConstantScalar{0}}; //!< 绝对温度K，不小于0。
    };
    /**
     * @struct emberfield::problem::FluxBoundary
     * @brief 外向热流参数，正号表示热量离开活动域。
     * @code
     * FluxBoundary b{ConstantScalar{-100}};
     * @endcode
     */
    struct FluxBoundary {
        ScalarField flux_{ConstantScalar{0}}; //!< W/m²，有符号。
    };
    /**
     * @struct emberfield::problem::ConvectionBoundary
     * @brief 对流换热参数，不表示求解流场。
     * @code
     * ConvectionBoundary b{ConstantScalar{20},ConstantScalar{293.15}};
     * @endcode
     */
    struct ConvectionBoundary {
        ScalarField coefficient_{ConstantScalar{0}}; //!< 换热系数W/(m² K)，非负。
        ScalarField ambientTemperature_{ConstantScalar{0}}; //!< 环境温度K，非负。
    };
    using BoundaryValue = std::variant<TemperatureBoundary, FluxBoundary, ConvectionBoundary>; //!< 条件参数联合。
    /**
     * @struct emberfield::problem::BoundaryCondition
     * @brief 单个边界条件；作用位置与数值参数分开。
     * @code
     * BoundaryCondition b; b.value_=FluxBoundary{ConstantScalar{1}};
     * @endcode
     */
    struct BoundaryCondition {
        std::string id_; //!< 条件唯一id。
        RegionSelector region_; //!< 活动域余维一外侧选择。
        BoundaryValue value_; //!< 类型化条件参数。
    };
    /**
     * @enum NaturalOverlap
     * @brief 自然边界在同侧叠加的显式策略。
     */
    enum class NaturalOverlap {
        Error, //!< 检测到禁止的重叠时报告错误。
        Add //!< 对重叠区域的自然边界贡献求和。
    };
    /**
     * @struct emberfield::problem::InitialOverride
     * @brief 初始温度的区域覆盖，不影响求解器初猜。
     * @code
     * InitialOverride i; i.temperature_=ConstantScalar{300};
     * @endcode
     */
    struct InitialOverride {
        std::string id_; //!< 覆盖唯一id。
        RegionSelector region_; //!< 不重叠的活动域选择。
        ScalarField temperature_{ConstantScalar{0}}; //!< 初始绝对温度K。
    };
    /**
     * @struct emberfield::problem::InitialState
     * @brief 全域初温与互斥覆盖。
     * @code
     * InitialState i; i.defaultTemperature_=ConstantScalar{300};
     * @endcode
     */
    struct InitialState {
        ScalarField defaultTemperature_{ConstantScalar{0}}; //!< 必需全域默认初温。
        std::vector<InitialOverride> overrides_; //!< 可选不重叠覆盖。
    };
    /**
     * @struct emberfield::problem::TimeOptions
     * @brief 后向Euler时间区间；不实际执行推进。
     * @code
     * TimeOptions t{0,10,0.1,1000000};
     * @endcode
     */
    struct TimeOptions {
        double start_{}; //!< 起始秒数。
        double end_{}; //!< 结束秒数，严格大于start。
        double step_{}; //!< 正步长，最后一步允许截短。
        std::size_t maxSteps_{1000000}; //!< 最大步数。
    };
    /**
     * @struct emberfield::problem::Discretization
     * @brief 连续Lagrange空间与自动积分选项。
     * @code
     * Discretization d; d.order_=1;
     * @endcode
     */
    struct Discretization {
        unsigned order_{1}; //!< 温度空间阶次，独立于几何阶次。
    };
    /**
     * @enum LinearMethod
     * @brief 已有线性求解器的方法标识。
     */
    enum class LinearMethod {
        BiCgStab, //!< 选择 BiCGStab。
        Cg //!< 选择 CG。
    };
    /**
     * @enum InitialGuess
     * @brief 数值初猜策略。
     */
    enum class InitialGuess {
        Zero, //!< 从零向量开始。
        PreviousStep //!< 用上一接受步温度作为初值。
    };
    /**
     * @enum PreconditionerKind
     * @brief 指定算例配置中的固定线性预条件动作。
     */
    enum class PreconditionerKind {
        Identity, //!< 恒等动作。
        Diagonal, //!< 使用逆对角缩放。
        BlockSor, //!< 使用块内单向 SOR。
        BlockSsor, //!< 使用块内对称 SOR。
        BlockCholesky //!< 使用局部 Cholesky 因子。
    };
    /**
     * @struct emberfield::problem::PreconditionerOptions
     * @brief 保存局部预条件配置，不暴露求解模块或JSON类型。
     * @code
     * PreconditionerOptions pc; pc.kind_=PreconditionerKind::BlockSsor;
     * @endcode
     */
    struct PreconditionerOptions {
        PreconditionerKind kind_{PreconditionerKind::Identity}; //!< 默认保留恒等动作。
        std::size_t blockSize_{32}; //!< 连续块行数1..128。
        double omega_{1}; //!< SOR/SSOR松弛系数，0<omega<2。
        std::size_t localSweeps_{1}; //!< SOR固定扫描数；其它动作必须为1。
        bool backward_{false}; //!< 仅BlockSor可指定后扫。
        std::size_t maxDeviceBytes_{536870912}; //!< 局部计划候选设备预算。
    };
    /*!
     * @brief 返回预条件动作的稳定名字。
     * @param[in] kind 合法枚举。
     * @pre 无。
     * @return 协议字符串；非法枚举抛invalid_argument。
     * @code
     * auto name=preconditionerName(pc.kind_);
     * @endcode
     */
    std::string_view preconditionerName(PreconditionerKind kind);
    /**
     * @struct emberfield::problem::LinearOptions
     * @brief 保存线性求解与固定预条件配置。
     * @code
     * LinearOptions options; options.method_=LinearMethod::Cg;
     * @endcode
     */
    struct LinearOptions {
        LinearMethod method_{LinearMethod::BiCgStab}; //!< 方法。
        PreconditionerOptions preconditioner_; //!< 固定线性预条件动作。
        double relativeTolerance_{1e-8}; //!< 非负相对容差。
        double absoluteTolerance_{1e-12}; //!< 非负绝对容差，至少一项为正。
        std::size_t maxIterations_{1000}; //!< 正迭代上限。
        InitialGuess initialGuess_{InitialGuess::Zero}; //!< 与物理初温分离。
    };
    /**
     * @enum OutputField
     * @brief 可选物理场。
     */
    enum class OutputField {
        Temperature, //!< 温度。
        TemperatureGradient, //!< 温度梯度。
        HeatFlux //!< 热通量密度。
    };
    /**
     * @enum RegionStatistic
     * @brief 区域统计量。
     */
    enum class RegionStatistic {
        TemperatureMin, //!< 区域最低温度。
        TemperatureMax, //!< 区域最高温度。
        TemperatureMean, //!< 区域平均温度。
        StoredEnergy //!< 区域储热量。
    };
    /*!
     * @brief 场的协议名字。
     * @param[in] value 枚举。
     * @pre 无。
     * @return 稳定名字；非法invalid_argument。
     * @code
     * auto name=outputFieldName(OutputField::Temperature);
     * @endcode
     */
    std::string_view outputFieldName(OutputField value);
    /*!
     * @brief 统计量的协议名字。
     * @param[in] value 枚举。
     * @pre 无。
     * @return 稳定名字；非法invalid_argument。
     * @code
     * auto name=regionStatisticName(RegionStatistic::TemperatureMean);
     * @endcode
     */
    std::string_view regionStatisticName(RegionStatistic value);
    /**
     * @struct emberfield::problem::OutputLimits
     * @brief 输出资源上限；仅约束输出模块增量资源。
     * @code
     * OutputLimits limits;
     * @endcode
     */
    struct OutputLimits {
        std::size_t maxPoints_{4000000}; //!< 活动顶点。
        std::size_t maxCells_{1000000}; //!< 活动单元。
        std::size_t maxHostBytes_{1073741824}; //!< 主机缓存字节。
        std::size_t maxDeviceBytes_{536870912}; //!< 设备缓存字节。
        std::size_t batchCells_{4096}; //!< 单批单元。
        std::size_t maxFrames_{1000000}; //!< 帧数。
        std::size_t maxMonitors_{1000}; //!< 监测数。
        std::uint64_t maxOutputBytes_{107374182400ULL}; //!< 文件总字节。
    };
    /**
     * @struct emberfield::problem::EnergyOptions
     * @brief 热量诊断容差，不改变求解收敛判断。
     * @code
     * EnergyOptions e;
     * @endcode
     */
    struct EnergyOptions {
        bool enabled_{true}; //!< 启用热量报告。
        double absoluteToleranceW_{1e-8}; //!< 绝对功率容差。
        double relativeTolerance_{1e-8}; //!< 相对容差。
    };
    /**
     * @struct emberfield::problem::NodeMonitor
     * @brief 原始节点标签定位。
     * @code
     * NodeMonitor m{1};
     * @endcode
     */
    struct NodeMonitor {
        std::uint64_t nodeTag_{}; //!< 正节点标签。
    };
    /**
     * @struct emberfield::problem::PointMonitor
     * @brief 米制位置定位。
     * @code
     * PointMonitor m;
     * @endcode
     */
    struct PointMonitor {
        std::array<double, 3> positionM_{}; //!< 米制位置。
        double toleranceM_{1e-10}; //!< 非负定位容差。
    };
    /**
     * @struct emberfield::problem::RegionMonitor
     * @brief 区域积分和极值。
     * @code
     * RegionMonitor m;
     * @endcode
     */
    struct RegionMonitor {
        RegionSelector region_; //!< 活动同维区域。
        std::vector<RegionStatistic> statistics_{RegionStatistic::TemperatureMean}; //!< 有序统计选择。
    };
    /**
     * @struct emberfield::problem::MonitorDefinition
     * @brief 监测身份和类型化定位。
     * @code
     * MonitorDefinition m{"sensor",NodeMonitor{1}};
     * @endcode
     */
    struct MonitorDefinition {
        std::string id_; //!< 唯一显示名称。
        std::variant<NodeMonitor, PointMonitor, RegionMonitor> value_; //!< 定位变体。
    };
    /**
     * @struct emberfield::problem::OutputOptions
     * @brief 结果输出意图；不负责创建文件或生成场。
     * @code
     * OutputOptions o; o.energy_.enabled_=true;
     * @endcode
     */
    struct OutputOptions {
        std::vector<OutputField> fields_{OutputField::Temperature}; //!< 温度及可选梯度、热流。
        EnergyOptions energy_; //!< 能量诊断。
        std::vector<MonitorDefinition> monitors_; //!< 有序监测。
        OutputLimits limits_; //!< 分配和输出上限。
    };
    /**
     * @struct emberfield::problem::CaseDefinition
     * @brief 完整算例值对象，通过组合解耦物理、离散与运行配置。
     * @details 使用前调用validateCase；文件解析和网格绑定不在本类内。
     * 标准容器负责RAII，复制独立拥有，移动后需重新校验才可再次绑定。
     * @code
     * CaseDefinition c; c.name_="plate";
     * @endcode
     */
    struct CaseDefinition {
        unsigned schemaVersion_{1}; //!< 语义协议主版本。
        std::string name_; //!< 显示名称。
        std::string description_; //!< 说明。
        double coordinateScale_{1}; //!< 网格坐标到米的正缩放。
        Analysis analysis_; //!< 分析模型。
        std::vector<Material> materials_; //!< 材料库。
        std::vector<MaterialAssignment> materialAssignments_; //!< 区域分配。
        std::vector<VolumeSource> sources_; //!< 可叠加体源。
        std::vector<BoundaryCondition> boundaries_; //!< 外边界条件。
        NaturalOverlap naturalOverlap_{NaturalOverlap::Error}; //!< 同侧自然条件叠加策略。
        std::optional<InitialState> initialState_; //!< 仅瞬态。
        std::optional<TimeOptions> time_; //!< 仅瞬态，方法固定后向Euler。
        Discretization discretization_; //!< 连续Lagrange、自动积分。
        LinearOptions linearSolver_; //!< 恒等预条件、失败终止。
        OutputOptions output_; //!< VTU温度输出意图。
    };
    /*!
     * @brief 检查源与边界是否包含时间函数。
     * @param[in] definition 已验证定义。
     * @pre 定义合法，材料和初态为常量。
     * @return 任意物理条件包含时间表时为true。
     * @code
     * if(hasTimeDependentFields(c)) useEvolution();
     * @endcode
     */
    inline bool hasTimeDependentFields(const CaseDefinition& definition) noexcept {
        for (const auto& source : definition.sources_) {
            if (std::holds_alternative<TimeTableScalar>(source.value_)) {
                return true;
            }
        }
        for (const auto& boundary : definition.boundaries_) {
            if (const auto* g = std::get_if<TemperatureBoundary>(&boundary.value_)) {
                if (std::holds_alternative<TimeTableScalar>(g->temperature_)) {
                    return true;
                }
            }
            else if (const auto* q = std::get_if<FluxBoundary>(&boundary.value_)) {
                if (std::holds_alternative<TimeTableScalar>(q->flux_)) {
                    return true;
                }
            }
            else if (const auto* h = std::get_if<ConvectionBoundary>(&boundary.value_)) {
                if (std::holds_alternative<TimeTableScalar>(h->coefficient_) ||
                    std::holds_alternative<TimeTableScalar>(h->ambientTemperature_)) {
                    return true;
                }
            }
        }
        return false;
    }
} // namespace emberfield::problem
