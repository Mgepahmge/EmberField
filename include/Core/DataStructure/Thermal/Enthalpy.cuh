/**
 * @file include/Core/DataStructure/Thermal/Enthalpy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义积分点焓差求积的输入、结果及错误状态。
 *
 * @details HeatCapacityLaw 关联材料公式、单位换算和有效温区，EnthalpyInput 提供各点的
 * 温度及误差预算。EnthalpyResult 将体积焓差、等效体积热容和诊断状态按点返回。
 * 三种记录在主机和 CUDA 设备间共用，调用方负责表达式的存储及其地址空间。
 */
#pragma once
#include <Core/DataStructure/Expression/Program.cuh>
#include <cstddef>

namespace emberfield::thermal {
    /**
     * @struct HeatCapacityLaw
     * @brief 借用一个已准备的热容公式及其有效温区。
     *
     * @details 求积把温度（K）传入 program，并将其数值乘 scale 得到体积热容。
     * 公式本身返回体积热容时，scale 取 1。公式返回质量比热时，
     * scale 取以 kg/m³ 表示的常量密度。换算前后的热容均须有限且严格为正。
     *
     * @par 有效温区与公式分段
     * minimumTemperature 与 maximumTemperature 组成闭合有效温区，须有限且满足
     * 0 <= minimumTemperature < maximumTemperature。旧温度与候选温度均须落在有效温区内。
     * program 内部的显式区间按左闭右开解析，区间间隙和未覆盖部分使用默认公式。
     * 例如某显式段在材料允许的最高温度处结束，同温求值落于该点时使用覆盖该点的后段或默认公式。
     *
     * @par 借用与复用
     * program 只借用已校验的指令及分段数组。多个积分点可以复制同一视图并分别提供温度。
     * 复制 HeatCapacityLaw 不转移所有权，也不复制底层数组。发送该记录到 GPU 前，
     * 须使用设备可读的程序地址建立视图。其指针指向的数组应保留到求积完成。
     *
     * @par 使用示例
     * 假设 program 是已准备的主机表达式程序，返回 J/(kg·K)。
     * @code{.cpp}
     * const emberfield::expression::ProgramView view{
     *     program.instructions.data(),
     *     program.segments.data(),
     *     program.segments.size(),
     *     program.fallback
     * };
     * const emberfield::thermal::HeatCapacityLaw law{view, 7850.0, 273.15, 1200.0};
     * const emberfield::thermal::EnthalpyInput input{300.0, 325.0, 1e-5};
     * const auto result = emberfield::algorithms::thermal::integrateEnthalpy(law, input);
     * if (result.status != emberfield::thermal::EnthalpyStatus::ok) {
     *     reportMaterialFailure(result.status, result.lower, result.upper);
     * }
     * @endcode
     * reportMaterialFailure 为调用方提供的诊断函数，program 在求积返回后方可释放。
     */
    struct HeatCapacityLaw {
        expression::ProgramView program; //!< 已校验的表达式程序视图。
        double scale; //!< 从公式数值到体积热容的正有限乘数。
        double minimumTemperature; //!< 有效温区下界，单位 K。
        double maximumTemperature; //!< 有效温区上界，单位 K。
    };

    /**
     * @struct EnthalpyInput
     * @brief 指定一对求积温度及焓差误差预算。
     *
     * @details previousTemperature 是旧状态的积分点温度，temperature 是候选温度。
     * 由调用方先将节点温度插值到同一空间积分点，再填写这两个字段。
     * 保留起止顺序可判定焓差符号。相等时返回该温度的体积热容，焓差为零。
     *
     * absoluteTolerance 是该点焓差的绝对预算，单位 J/m³。它用于分配面板预算及
     * 验收累计误差估计。调用方可根据步长、积分权重和整体误差目标预先确定预算。
     */
    struct EnthalpyInput {
        double previousTemperature; //!< 积分起点，单位 K。
        double temperature; //!< 积分终点，单位 K。
        double absoluteTolerance; //!< 焓差绝对误差预算，单位 J/m³，须有限且为正。
    };

    /**
     * @enum EnthalpyStatus
     * @brief 标记焓差求积的完成或失败原因。
     *
     * @details 状态描述单个积分点的数值处理结果。批量调用时每个点分别返回状态，
     * 无效温度、公式失败和非正物性可结合材料定义检查，精度或预算失败可结合区间及容差诊断。
     * CUDA 启动及同步错误由批量入口通过异常报告。
     */
    enum class EnthalpyStatus {
        ok, //!< 求积成功。
        invalidInput, //!< 温区、温度、乘数或误差预算非法。
        temperatureOutOfRange, //!< 温度落在有效温区之外。
        expressionError, //!< 选中的公式无法返回有限实数。
        nonPositiveCapacity, //!< 公式返回的热容有限但小于或等于零。
        numericalRange, //!< 换算结果、平均热容或非零焓差超出可用的双精度范围。
        precisionLimit, //!< 无法在子区间放置不同的内部节点，或二分中点与端点重合。
        quadratureLimit //!< 细分深度、面板数或累计误差超出预算。
    };

    /**
     * @struct EnthalpyResult
     * @brief 保存有效体积热容、焓差以及用于上层诊断的信息。
     *
     * @details 仅在 status 为 EnthalpyStatus::ok 时，meanCapacity、difference 和
     * estimatedError 才构成可用的结果。温度不同时，meanCapacity 是整个温区的
     * 平均体积热容，difference 是它与有向温差的乘积。温度相同时，
     * meanCapacity 取该点体积热容，其余两个量为零。
     *
     * @par 诊断区间
     * 成功时 lower 和 upper 是排序后的温度端点。公式或面板计算失败时，
     * 两字段指向出错的子区间，同温取值失败时两字段均为该温度。
     * 超出有效温区或最终累计量验收失败时，两字段给出整个请求的温区。
     * invalidInput 时两字段均为零。所有失败状态的三个数值结果字段均置零。
     *
     * 批量结果与输入同序，上层可按索引补充材料标识、单元和积分点编号。
     * estimatedError 是绝对误差估计，按空间积分权重汇总等操作由调用方负责。
     */
    struct EnthalpyResult {
        EnthalpyStatus status; //!< 求积状态。
        double meanCapacity; //!< 有效体积热容，单位 J/(m³·K)。
        double difference; //!< 从旧温度到候选温度的焓差，单位 J/m³。
        double estimatedError; //!< 焓差绝对误差估计，单位 J/m³。
        double lower; //!< 积分区间或诊断区间的下端点，单位 K。
        double upper; //!< 积分区间或诊断区间的上端点，单位 K。
    };
} // namespace emberfield::thermal
