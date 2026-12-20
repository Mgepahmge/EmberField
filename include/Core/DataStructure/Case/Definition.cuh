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
#include <Core/DataStructure/Expression/Program.cuh>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

/**
 * @namespace emberfield::problem
 * @brief 提供类型化热传导算例及其运行、诊断数据契约。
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
     * @brief 以物理组为叶节点的区域选择树。
     *
     * @details 叶节点指定物理组维数，并以标签或名称选择一个组。集合节点使用 dimension_=-1，
     * 由子节点确定维数，并集和交集至少有一个操作数，差集按次序接收基区域和扣除区域。
     * 同一棵树的叶节点须符合使用位置要求的维数。算例校验检查树形和递归深度，
     * 绑定阶段才根据实际网格解析组内容及集合运算。
     *
     * @code{.cpp}
     * RegionSelector region;
     * region.dimension_ = 2;
     * region.tag_ = 11;
     * @endcode
     */
    struct RegionSelector {
        RegionKind kind_{RegionKind::PhysicalGroup}; //!< 运算类型。
        int dimension_{-1}; //!< 物理组维数；集合节点使用-1，由子树确定。
        std::optional<std::int64_t> tag_; //!< 按标签选择时填写，与 name_ 互斥。
        std::optional<std::string> name_; //!< 按名称选择时填写，与 tag_ 互斥。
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
     * @brief 定义分析时域、活动区域及几何尺度。
     *
     * @details 默认是二维稳态。二维须提供有限正厚度，三维使用实体体积且 thickness_ 留空。
     * 活动域在二维选择面单元，在三维选择体单元。geometryTolerance_ 以缩放后的米制坐标计。
     */
    struct Analysis {
        AnalysisType type_{AnalysisType::Steady}; //!< 时间类型。
        SpaceModel space_{SpaceModel::Planar2d}; //!< 空间模型。
        RegionSelector domain_; //!< 非空活动域。
        std::optional<double> thickness_; //!< 二维厚度，单位 m，必须为正。三维留空。
        double geometryTolerance_{1e-12}; //!< XY平面检查容差，米。
    };

    /**
     * @brief 表示直接给定的常量或已准备的材料温度函数。
     *
     * @details ConstantScalar 用于直接构造内存算例，PreparedFunction 同时保存公式和程序。
     * 函数形参表示局部绝对温度，单位 K。返回值采用所在材料字段的单位。
     * 两种形式都可通过 materialConstant 查询全域常量。
     */
    using MaterialField = ScalarField; //!< 以绝对温度为形参的材料标量场。

    /*!
     * @brief 提取热材料的全域常量。
     * @param[in] field 内存常量或已编译的温度函数。
     * @return 按值返回给定常量或无分段的折叠常量，其余情况返回空。
     */
    [[nodiscard]] inline std::optional<double> materialConstant(const MaterialField& field) noexcept {
        return scalarConstant(field);
    }

    /**
     * @struct emberfield::problem::Material
     * @brief 保存可被多个活动区域引用的热材料及其绝对温度关系。
     *
     * @details 每种材料持有自己的标识、导热系数以及可选的蓄热参数。材料与活动区域的关系由
     * MaterialAssignment 建立，同一材料可被多处引用。导热系数、质量比热和体积热容可以直接
     * 提供常量，也可以保存已编译的温度函数。温度函数的形参表示积分点的绝对温度，单位 K。
     *
     * @par 热容量与物理约束
     * 可直接给定体积热容，也可成对给定常量密度与质量比热，由二者乘积得到体积热容。
     * 两种表示互斥。瞬态须选择其中一种，稳态允许省略。所有实际使用的物性及热容乘积须
     * 有限且严格为正。默认零导热系数只用于构造草稿，提交定义前须填写有效值。
     *
     * @par 所有权与分析用途
     * 复制材料会复制其参数及已准备函数数据。JSON 解码后原输入缓冲可以释放。
     * 稳态分派只读取导热系数的常量状态，瞬态同时检查所提供的热容。常物性路径复用已折叠
     * 数值，按单元取得积分所需系数。材料参数若有变更，调用方应重新校验并绑定算例定义。
     *
     * @par 使用示例
     * 从内存构造一份可供瞬态使用的常物性材料，直接提供体积热容。
     * @code{.cpp}
     * emberfield::problem::Material material;
     * material.id_ = "solid";
     * material.conductivity_ = emberfield::problem::ConstantScalar{15.0};
     * material.volumetricHeatCapacity_ = emberfield::problem::ConstantScalar{3.9e6};
     * // 将 material 加入算例的材料库，并在材料分配中引用 solid。
     * @endcode
     *
     * @par 有效温区
     * 三个可选温区分别约束对应材料函数的输入。按 [下界, 上界] 顺序保存有限绝对温度，单位
     * K，下界非负且严格小于上界。两端均可取。温区用于积分点的物理有效性检查，表达式内部仍以左闭右开的分段选择公式。温区缺省时，材料求值接受全部有限非负温度。
     *
     * 有效温区属于具体物性。活动单元使用的物性一旦声明温区，即使公式已折叠成常量也走候选取样路径。稳态只使用导热率及其温区。瞬态再使用体热容，或以常量密度和比热计算蓄热。
     *
     * @see emberfield::problem::MaterialField
     * @see emberfield::problem::MaterialAssignment
     */
    struct Material {
        std::string id_; //!< 算例材料库中的唯一标识。
        std::string displayName_; //!< 可选显示名。
        MaterialField conductivity_{ConstantScalar{0}}; //!< 导热率，单位 W/(m·K)，有效取值须严格为正。
        std::optional<ScalarField> density_; //!< 可选常量密度，单位 kg/m³，与 specificHeat_ 成对。
        std::optional<MaterialField> specificHeat_; //!< 可选质量比热，单位 J/(kg·K)。
        std::optional<MaterialField> volumetricHeatCapacity_; //!< 可选体热容，单位 J/(m³·K)，与密度和比热表示互斥。
        std::optional<std::array<double, 2>> conductivityRange_; //!< 导热率的闭合有效温区，单位 K。
        std::optional<std::array<double, 2>> specificHeatRange_; //!< 质量比热的闭合有效温区，单位 K。
        std::optional<std::array<double, 2>> volumetricHeatCapacityRange_; //!< 体积热容的闭合有效温区，单位 K。
    };

    /**
     * @struct emberfield::problem::MaterialAssignment
     * @brief 将活动域内的一个同维区域关联到既有材料标识。
     *
     * @details 材料标识在定义验证时解析。网格绑定后，每个活动单元须由唯一分配项覆盖。
     */
    struct MaterialAssignment {
        std::string id_; //!< 分配唯一id。
        RegionSelector region_; //!< 活动域内区域。
        std::string material_; //!< 材料id。
    };

    /**
     * @struct emberfield::problem::VolumeSource
     * @brief 将有符号体功率密度施加到同维活动区域。
     *
     * @details 正值向模型输入热量，负值表示移除热量。多个源覆盖同一单元时累加。
     * 稳态体源须具有全域常量。瞬态体源的表达式形参为绝对物理时间，单位 s，
     * 初始状态取起始时刻的样本，候选步使用步末取样所得的功率密度。
     */
    struct VolumeSource {
        std::string id_; //!< 源唯一id。
        RegionSelector region_; //!< 作用域。
        ScalarField value_{ConstantScalar{0}}; //!< 体功率密度，单位 W/m³，允许正值、零和负值。
    };

    /**
     * @struct emberfield::problem::TemperatureBoundary
     * @brief 保存以 K 为单位的规定绝对温度，瞬态允许时变。
     *
     * @details 稳态使用全域常量。瞬态在起点和各候选步末读取公式。
     * 同一自由度来自多个边界时，各来源在本次取样的值须一致。每次取样须有限且非负。
     */
    struct TemperatureBoundary {
        ScalarField temperature_{ConstantScalar{0}}; //!< 绝对温度K，不小于0。
    };

    /**
     * @struct emberfield::problem::FluxBoundary
     * @brief 保存有符号外向热流密度，正值表示流出活动域。
     *
     * @details 稳态使用全域常量，瞬态允许以绝对物理时间表示热流密度。
     * 负值对应向活动域输入热量，零值对该侧的热量收支无贡献。
     */
    struct FluxBoundary {
        ScalarField flux_{ConstantScalar{0}}; //!< W/m²，有符号。
    };

    /**
     * @struct emberfield::problem::ConvectionBoundary
     * @brief 保存对流换热系数与环境温度。
     *
     * @details 外向功率密度为 h(T−T∞)。瞬态的两个字段各自可以是时间表达式，
     * 在同一个物理时刻采样。换热系数和环境绝对温度均须有限且非负，
     * 两者乘积须可表示。零换热系数允许产生零贡献。稳态要求两个字段均具有全域常量。
     */
    struct ConvectionBoundary {
        ScalarField coefficient_{ConstantScalar{0}}; //!< 换热系数W/(m² K)，非负。
        ScalarField ambientTemperature_{ConstantScalar{0}}; //!< 环境温度K，非负。
    };

    using BoundaryValue = std::variant<TemperatureBoundary, FluxBoundary, ConvectionBoundary>; //!< 条件参数联合。

    /**
     * @struct emberfield::problem::BoundaryCondition
     * @brief 将一个类型化热边界条件关联到活动域的外侧。
     *
     * @details 选择器在二维指向边，在三维指向面。绑定阶段将所选侧定位到活动域，
     * 并按边界类型处理重叠。自然侧贡献可按 NaturalOverlap 决定是否叠加，
     * 同一温度自由度的多个规定温度来源须通过一致性检查。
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
     * @brief 用指定常量初温覆盖一个同维活动区域。
     */
    struct InitialOverride {
        std::string id_; //!< 覆盖唯一id。
        RegionSelector region_; //!< 不重叠的活动域选择。
        ScalarField temperature_{ConstantScalar{0}}; //!< 有限非负的常量绝对温度，单位 K。
    };

    /**
     * @struct emberfield::problem::InitialState
     * @brief 为瞬态物理初态提供全域温度与局部覆盖。
     *
     * @details 先采用默认常量温度，再对选中单元应用互不重叠的覆盖。
     * 初值归并时，共享自由度上的来源须一致，并且必须满足起始时刻的规定温度。
     * 数值求解初猜由 LinearOptions 单独决定。
     */
    struct InitialState {
        ScalarField defaultTemperature_{ConstantScalar{0}}; //!< 必需全域默认绝对温度。
        std::vector<InitialOverride> overrides_; //!< 可选不重叠覆盖。
    };

    /**
     * @struct emberfield::problem::TimeOptions
     * @brief 保存后向 Euler 的时间区间与时间步预算。
     *
     * @details 起止时刻、名义步长均以秒计。初始值构成零长度区间，使用前须填写有效区间及正步长。
     * 推进阶段可在末端截短，并在时变参数表节点插入分割。maxSteps_ 约束实际接受的步数，
     * 事件分割可能使实际步数大于名义步数。
     */
    struct TimeOptions {
        double start_{}; //!< 起始秒数。
        double end_{}; //!< 结束秒数，严格大于start。
        double step_{}; //!< 正步长，最后一步允许截短。
        std::size_t maxSteps_{1000000}; //!< 允许推进的最大步数，须严格为正。
    };

    /**
     * @struct emberfield::problem::Discretization
     * @brief 保存连续 Lagrange 温度空间的近似阶次。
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
     * @brief 保存算例所选固定线性预条件动作及局部资源参数。
     *
     * @details 恒等与对角动作要求块长和预算使用默认值。单向 SOR 支持后扫及多轮局部扫描。
     * SSOR 和 Cholesky 使用固定的应用流程，扫描数保持 1，后扫标志保持 false。
     * 只有 SOR 与 SSOR 可改变松弛系数，单向 SOR 只能搭配当前算例支持的 BiCGStab 方法。
     * 块长和设备预算在局部块准备时使用，其中预算以字节为单位。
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
     * @brief 返回固定线性预条件动作的协议标识。
     * @param[in] kind 要映射的枚举值。
     * @return 指向静态字符串的稳定标识。
     * @throws std::invalid_argument 枚举值未知。
     */
    std::string_view preconditionerName(PreconditionerKind kind);

    /**
     * @struct emberfield::problem::LinearOptions
     * @brief 保存线性方法、预条件子、容差和数值初猜策略。
     *
     * @details 默认使用 BiCGStab 与恒等预条件。绝对容差和相对容差必须有限且非负，
     * 且至少一项为正。PreviousStep 仅适用于瞬态，从上一已接受温度构造初猜。
     * 求解器使用本配置和当步方程，物理初态仍由 InitialState 决定。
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
     * @struct emberfield::problem::NonlinearOptions
     * @brief 保存稳态候选或单个瞬态步的 Picard 求解控制。
     *
     * @details
     * 外层接受阈值取绝对功率容差与初始自由行残差范数乘相对容差中的较大者。相对容差有限且位于 [0,
     * 1)，绝对容差有限且严格为正。迭代上限计数各步尝试的冻结线性子问题，须为正整数。每轮可按 (0, 1]
     * 内的固定松弛系数更新自由温度，规定温度保持精确投影。
     *
     * initialTemperature_ 是可选的稳态统一初猜，须为有限非负 K
     * 值。缺省时由会话根据规定温度或正对流环境温度计算。瞬态始终使用已接受的历史温度作为 Picard
     * 初猜，首步历史来自初态配置。
     *
     * 本结构与 LinearOptions 分别控制外层 Picard 和每次线性子问题。设置这些字段后，是否启用 Picard
     * 仍由本次分析实际使用的材料字段决定。
     */
    struct NonlinearOptions {
        double relativeTolerance_{1e-6}; //!< 相对于初始自由行残差的容差。
        double absoluteTolerance_{1e-8}; //!< 绝对功率容差，单位 W。
        std::size_t maxIterations_{50}; //!< Picard 子问题次数上限。
        double relaxation_{1}; //!< 自由节点的固定松弛系数。
        std::optional<double> initialTemperature_; //!< 稳态统一初猜，单位 K。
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
     * @brief 返回物理输出场的协议标识。
     * @param[in] value 要映射的枚举值。
     * @return 指向静态字符串的稳定标识。
     * @throws std::invalid_argument 枚举值未知。
     */
    std::string_view outputFieldName(OutputField value);
    /*!
     * @brief 返回区域统计量的协议标识。
     * @param[in] value 要映射的枚举值。
     * @return 指向静态字符串的稳定标识。
     * @throws std::invalid_argument 枚举值未知。
     */
    std::string_view regionStatisticName(RegionStatistic value);

    /**
     * @struct emberfield::problem::OutputLimits
     * @brief 限制场输出、监测及输出准备所需的资源。
     *
     * @details 主机和设备字节数限制输出阶段增量资源，batchCells_ 控制逐批后处理规模。
     * 文件字节数限制累计输出，求解器工作区使用各自的预算。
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
     * @brief 控制热平衡诊断是否启用及功率误差容差。
     *
     * @details 非初态使用绝对功率容差与按功率尺度缩放的相对容差。
     * 线性求解收敛判定由 LinearOptions 管理。
     */
    struct EnergyOptions {
        bool enabled_{true}; //!< 启用热量报告。
        double absoluteToleranceW_{1e-8}; //!< 非负绝对功率容差，单位 W。
        double relativeTolerance_{1e-8}; //!< 相对容差。
    };

    /**
     * @struct emberfield::problem::NodeMonitor
     * @brief 通过原网格的正节点标签定位温度采样点。
     */
    struct NodeMonitor {
        std::uint64_t nodeTag_{}; //!< 正节点标签。
    };

    /**
     * @struct emberfield::problem::PointMonitor
     * @brief 通过缩放后的三分量米制坐标定位温度采样点。
     */
    struct PointMonitor {
        std::array<double, 3> positionM_{}; //!< 米制位置。
        double toleranceM_{1e-10}; //!< 非负定位容差。
    };

    /**
     * @struct emberfield::problem::RegionMonitor
     * @brief 在选中活动单元的区域上计算所请求的统计量。
     */
    struct RegionMonitor {
        RegionSelector region_; //!< 活动同维区域。
        std::vector<RegionStatistic> statistics_{
            RegionStatistic::TemperatureMean}; //!< 有序且唯一的统计项，储热量仅限瞬态。
    };

    /**
     * @struct emberfield::problem::MonitorDefinition
     * @brief 为节点、空间点或区域监测指定唯一标识和定位参数。
     */
    struct MonitorDefinition {
        std::string id_; //!< 算例内唯一的监测标识。
        std::variant<NodeMonitor, PointMonitor, RegionMonitor> value_; //!< 定位变体。
    };

    /**
     * @struct emberfield::problem::OutputOptions
     * @brief 组合物理场、热平衡、监测和输出资源限制。
     *
     * @details 温度场必须包含且默认启用。梯度、热流与监测统计按需请求，热平衡诊断默认开启。
     * 监测按定义顺序进行，区域监测可请求多项统计。字段组合和资源规模由算例校验及输出准备核对。
     */
    struct OutputOptions {
        std::vector<OutputField> fields_{OutputField::Temperature}; //!< 温度及可选梯度、热流。
        EnergyOptions energy_; //!< 能量诊断。
        std::vector<MonitorDefinition> monitors_; //!< 有序监测。
        OutputLimits limits_; //!< 分配和输出上限。
    };

    /**
     * @struct emberfield::problem::CaseDefinition
     * @brief 持有热传导算例的完整内存定义。
     *
     * @details 本类型是可复制的主机值对象。材料、区域树、时间场、条件和配置由标准容器或值成员持有。
     * 材料若使用表达式，定义会保留已编译程序和源文本。绑定快照可独立于调用方的原定义使用。
     * Backend 用定义进行语义校验和网格绑定，Frontend 负责从文件建立定义及发布结果。
     *
     * @par 物理定义的组合约束
     * 先确定分析维数和活动域，再建立材料库及覆盖活动域的分配。
     * 材料、体源、初温覆盖和区域监测使用活动域同维选择器，边界使用余维一选择器。
     * 几何绑定检查选择结果和覆盖关系。二维提供厚度，三维直接使用物理体积。
     * 物理输入采用 SI 单位，所有温度值为 K。
     *
     * @par 稳态与瞬态
     * 稳态留空 initialState_ 和 time_。瞬态同时提供二者，且材料须有热容量。
     * 时变体源和边界在求解所需时刻采样，初温保存起始物理状态。
     * 离散阶次、线性方法和输出选项分别用于空间准备、迭代求解与后处理。
     *
     * @par 使用顺序
     * 构造完成后通过 Backend 的 validateCase 检查字段和引用，利用 Diagnostics::hasErrors
     * 决定是否进入网格绑定。通过内存校验的定义仍须在绑定时验证区域存在、几何维数及分配覆盖。
     * 默认构造值可作为填写起点，修改定义后应重新验证及绑定所依赖的准备资源。
     *
     * @code{.cpp}
     * // 包含 Backend/Case/Validation.cuh。网格须实际包含二维物理组 11。
     * CaseDefinition definition;
     * definition.name_ = "plate";
     * definition.analysis_.domain_.dimension_ = 2;
     * definition.analysis_.domain_.tag_ = 11;
     * definition.analysis_.thickness_ = 0.01;
     * Material material;
     * material.id_ = "steel";
     * material.conductivity_ = ConstantScalar{15.0};
     * definition.materials_.push_back(material);
     * definition.materialAssignments_.push_back({"plate", definition.analysis_.domain_, material.id_});
     * const auto diagnostics = validateCase(definition);
     * // diagnostics.hasErrors() 为 false 时可以继续绑定网格。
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
        std::optional<TimeOptions> time_; //!< 瞬态必填的时间区间及步长，采用后向 Euler。
        Discretization discretization_; //!< 连续Lagrange、自动积分。
        LinearOptions linearSolver_; //!< 线性求解器与预条件配置，默认 BiCGStab 和恒等预条件。
        NonlinearOptions nonlinearSolver_; //!< 变物性步内求解设置。
        OutputOptions output_; //!< 物理场、监测、热平衡及输出预算。
    };

    /*!
     * @brief 判断体源或边界中是否存在需要按时刻求值的表达式。
     *
     * @details 按定义顺序检查体源、规定温度、外向通量，以及对流的换热系数和环境温度。
     * 遇到任一无法提取全域常量的字段就返回 true。规模随源及边界数线性增长。
     *
     * @param[in] definition 待检查的内存算例。
     * @return 任一受检查字段需要按时刻求值时为 true。
     */
    inline bool hasTimeDependentFields(const CaseDefinition& definition) noexcept {
        for (const auto& source : definition.sources_) {
            if (!scalarConstant(source.value_)) {
                return true;
            }
        }
        for (const auto& boundary : definition.boundaries_) {
            if (const auto* g = std::get_if<TemperatureBoundary>(&boundary.value_)) {
                if (!scalarConstant(g->temperature_)) {
                    return true;
                }
            }
            else if (const auto* q = std::get_if<FluxBoundary>(&boundary.value_)) {
                if (!scalarConstant(q->flux_)) {
                    return true;
                }
            }
            else if (const auto* h = std::get_if<ConvectionBoundary>(&boundary.value_)) {
                if (!scalarConstant(h->coefficient_) || !scalarConstant(h->ambientTemperature_)) {
                    return true;
                }
            }
        }
        return false;
    }
} // namespace emberfield::problem
