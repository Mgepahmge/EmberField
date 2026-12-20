/**
 * @file include/Core/DataStructure/Thermal/MaterialSampling.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义积分点温度缓存、材料定律和物性取样结果。
 *
 * @details 调用方按空间求积次序保存积分点温度，按材料索引共享已准备的表达式。
 * 稳态模式只读取 ConductivityLaw，求解所需的材料样本不依赖热容字段。
 * 瞬态模式在同一材料记录中选择一种蓄热表示。使用 volumetric 时取 C_v(T)，
 * 使用 specific 时取 c_p(T) 并乘常量密度，二者不会在同一次焓差计算中叠加。
 */
#pragma once
#include <Core/DataStructure/Thermal/Enthalpy.cuh>

namespace emberfield::thermal {
    /**
     * @enum PointTemperatureStatus
     * @brief 描述节点到积分点插值的结果。
     */
    enum class PointTemperatureStatus {
        ok, //!< 插值得到有限温度。
        invalidStencil, //!< 自由度数量、下标或基函数值不符合插值契约。
        nonFinite, //!< 有效节点温度或插值结果非有限。
    };

    /**
     * @struct PointTemperature
     * @brief 保存一次插值得到的积分点温度和诊断状态。
     *
     * @details 同一空间点的旧步记录可在候选步的全部材料取样中复用，
     * 每次更新候选状态时只需重新填充当前温度记录。两批记录须使用相同的点次序。
     */
    struct PointTemperature {
        double value_; //!< 插值温度，单位 K，插值失败时为零。
        PointTemperatureStatus status_; //!< 插值状态。
    };

    /**
     * @enum MaterialSampleField
     * @brief 指明材料取样中首个出错的输入或物性字段。
     */
    enum class MaterialSampleField {
        none, //!< 本点取样成功。
        material, //!< 积分点引用的材料索引越界。
        candidateTemperature, //!< 候选温度插值失败或非有限。
        previousTemperature, //!< 旧步温度插值失败或非有限。
        conductivity, //!< 导热率温区、表达式或正值检查失败。
        volumetricHeatCapacity, //!< 体积热容的焓差求积失败。
        specificHeat //!< 质量比热或乘密度后的焓差求积失败。
    };

    /**
     * @struct ConductivityLaw
     * @brief 借用导热率公式及其闭合有效温区。
     *
     * @details 公式以 K 为自变量，返回 W/(m·K)。分段与默认式沿用 ProgramView 的约定。
     * 调用方保证已校验的程序存储在执行端可读，并在求值期间保持有效且只读。
     */
    struct ConductivityLaw {
        expression::ProgramView program_; //!< 已准备的导热率表达式。
        double minimumTemperature_; //!< 有效温区下界，单位 K，有限且非负。
        double maximumTemperature_; //!< 有效温区上界，单位 K，有限且大于下界。
    };

    /**
     * @enum CapacityRepresentation
     * @brief 记录焓差所用原始热容字段。
     *
     * @details 该枚举是瞬态取样的选择，不表示两个热容字段同时参与计算。
     * 稳态取样不会读取此枚举或 capacity_。瞬态必须在材料配置阶段选定一种
     * 表示，并保证对应的表达式和换算因子已经准备好。
     */
    enum class CapacityRepresentation {
        volumetric, //!< 直接使用 Cv，换算乘数取 1。
        specific //!< 使用 cp，换算乘数为常量密度。
    };

    /**
     * @struct MaterialSamplingLaw
     * @brief 关联同一种材料的导热率定律及瞬态热容定律。
     *
     * @details 导热率和热容可以声明不同的有效温区。瞬态调用按 capacityRepresentation_
     * 选择体积热容或质量比热语义，后者通过 capacity_.scale 乘密度。
     *
     * @par 稳态与瞬态边界
     * 稳态路径只使用 conductivity_，capacity_ 和 capacityRepresentation_ 可以保持
     * 零初始化。瞬态路径必须提供与所选表示对应的容量定律：volumetric 表示公式
     * 返回 J/(m³·K)，specific 表示公式返回 J/(kg·K)，并且 capacity_.scale
     * 保存正有限的常量密度（kg/m³）。volumetric 路径在求积时使用单位乘数。
     *
     * @par 生命周期
     * 调用方在取样前准备材料表，多个积分点可以通过同一材料下标借用同一份程序。
     * 复制记录只复制视图和标量。主机表须引用主机可读存储，设备表须引用执行设备可读
     * 的存储。底层数组须保持有效且只读，直至所有借用它们的取样调用返回。
     *
     * @par 使用示例
     * 假设 kView 和 cpView 分别借用已准备的导热率和质量比热程序。
     * @code{.cpp}
     * using namespace emberfield::thermal;
     * const ConductivityLaw conductivity{kView, 273.15, 1200.0};
     * const MaterialSamplingLaw steady{conductivity, {}, CapacityRepresentation::volumetric};
     * const HeatCapacityLaw specificHeat{cpView, 7850.0, 273.15, 900.0};
     * const MaterialSamplingLaw transient{conductivity, specificHeat, CapacityRepresentation::specific};
     * @endcode
     * 将对应记录写入当前模式的材料表，并保持两个视图的底层程序存活。
     */
    struct MaterialSamplingLaw {
        ConductivityLaw conductivity_; //!< 当前候选温度下求值的导热率定律。
        HeatCapacityLaw capacity_; //!< 借用用于焓差的热容定律，稳态不读取。
        CapacityRepresentation capacityRepresentation_; //!< 需要蓄热时采用的原始热容字段。
    };

    /**
     * @enum ConductivitySampleStatus
     * @brief 区分导热率取样的温区、表达式与物性错误。
     */
    enum class ConductivitySampleStatus {
        ok, //!< 导热率取样成功或尚未执行。
        invalidRange, //!< 材料导热率温区端点非法。
        temperatureOutOfRange, //!< 候选温度超出导热率有效范围。
        expressionError, //!< 导热率公式无法求出有限实数。
        nonPositive //!< 导热率小于或等于零。
    };

    /**
     * @struct MaterialPointSample
     * @brief 保存一个积分点的候选温度、物性和首个失败的诊断信息。
     *
     * @details failedField_ 为 none 时可读取 conductivity_ 和 temperature_。
     * 稳态成功时只保证 temperature_ 和 conductivity_，enthalpy_ 保留零初始化。
     * 瞬态成功时 enthalpy_ 同时给出所选 C_v(T) 或 rho*c_p(T) 的有效体积热容、
     * 焓差和误差估计，未选择的容量表示不会额外贡献。
     * 失败时先检查 failedField_，再读取对应的温度、导热率或焓差状态。按输出下标和输入
     * 的材料索引定位单元、积分点及材料，enthalpy_ 的端点提供热容失败的诊断温区。
     *
     * @par 数值字段的使用
     * 有效体积热容以 J/(m³·K) 表示，有向焓差和绝对误差估计均以 J/m³ 表示。
     * 升温对应正焓差，降温对应负焓差。温差为零时仍可读取该点的有效体积热容。
     * 稳态下应由调用模式判定 enthalpy_ 未参与计算，零初始化的状态不代表已完成求积。
     */
    struct MaterialPointSample {
        MaterialSampleField failedField_; //!< 首个失败字段，none 表示成功。
        PointTemperatureStatus temperatureStatus_; //!< 温度字段失败时的插值状态。
        ConductivitySampleStatus conductivityStatus_; //!< 导热率字段失败时的状态。
        double temperature_; //!< 已取得的候选温度，单位 K。
        double conductivity_; //!< 取样成功时的导热率，单位 W/(m·K)。
        EnthalpyResult enthalpy_; //!< 瞬态焓差结果或热容字段的失败诊断。
    };
} // namespace emberfield::thermal
