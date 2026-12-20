/**
 * @file include/Core/Algorithms/Thermal/Enthalpy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供材料表达式的积分点焓差和平均热容求积。
 *
 * @details 提供单积分点的主机算法入口。调用方传入已准备的材料热容表达式、
 * 两个积分点温度和焓差误差预算。算法返回从旧温度到候选温度的有向焓差，
 * 以及在这两个状态之间与该焓差等效的体积热容。
 *
 * 主机入口与设备批量入口使用相同的分段选择、求积规则和状态类型。
 * 程序及其存储由调用方准备，可供多个积分点的求积重复借用。
 *
 * @see emberfield::thermal::HeatCapacityLaw
 * @see emberfield::operators::thermal::integrateEnthalpyBatch
 */
#pragma once
#include <Core/DataStructure/Thermal/Enthalpy.cuh>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 计算一对温度之间的体积焓差和有效平均热容。
     *
     * @details 将热容作为温度的函数，在同一个空间积分点上沿温度区间求积。
     * 温度积分的结果是单位体积的焓变，空间积分权重由后续离散过程施加。
     *
     * @par 焓差与等效热容
     * 设 a 为旧温度，b 为候选温度，C(T) 为表达式数值乘以 law.scale 后的体积热容。
     * 当 a 与 b 不同，先在 [min(a,b), max(a,b)] 上计算 C 的区间平均值，
     * 再乘有向温差 b-a。这样升温与降温共享同一求积区间，并避免在温差很小时
     * 通过两个参考焓相减再除以温差来计算平均热容。
     * 当 a 等于 b，按左闭右开规则读取该温度对应的体积热容，焓差和误差估计均取零。
     *
     * @par 分段、误差预算与终止
     * 1. 检查输入及材料有效温区，定位首个相交的显式分段。
     * 2. 依次积分显式分段和由默认公式覆盖的空隙。折叠后的常量直接提供段平均值，
     *    其他段在内部节点采用 10 点 Gauss／21 点 Kronrod 嵌套规则。
     * 3. 将给定的焓差绝对预算按温宽比例分给各求积面板。超限时二分面板，
     *    每个分段或空隙的最大二分深度为 12，每点最多评估 256 个非常值面板，
     *    包括后来被二分的面板。
     * 4. 按温宽加权累计平均热容和误差估计，再换算为有向焓差及非负绝对误差估计。
     *    累计误差估计须有限且不超过输入预算。
     *
     * @par 校验与诊断
     * 检查所有实际求值的样本以及热容换算结果。误差值是基于有限样本的数值估计。
     * 调用方负责保证整个积分温区内公式可积且物性有效。对过窄的非常值面板，
     * 若无法放置互异内部节点，则返回精度限制状态。失败结果携带相应温度或区间，
     * 可与调用方保存的材料、单元及积分点编号关联。
     *
     * @param[in] law 与积分点所属材料对应的热容表达式视图、换算乘数及有效温区。
     * @param[in] input 以 K 表示的旧温度和候选温度，以及单位为 J/m³ 的正有限绝对预算。
     * @pre 程序已准备且分段有序、互不重叠。程序底层存储可由主机读取，并在调用期间保持有效且只读。
     * @return 按值返回焓差、平均体积热容、误差估计及状态。仅当状态为 ok 时使用数值结果。
     * @note 使用调用期间的局部存储。数值失败通过 EnthalpyStatus 返回。
     *
     * @par 使用示例
     * 假设 programView 是由已准备的主机程序建立的视图，公式返回质量比热。
     * 保持该程序有效，用密度将比热换算为体积热容，再计算一个冷却积分点的焓变。
     * @code{.cpp}
     * const emberfield::thermal::HeatCapacityLaw law{
     *     programView, 7850.0, 273.15, 1200.0
     * };
     * const emberfield::thermal::EnthalpyInput input{420.0, 360.0, 1e-6};
     * const auto result = emberfield::algorithms::thermal::integrateEnthalpy(law, input);
     * if (result.status != emberfield::thermal::EnthalpyStatus::ok) {
     *     reportMaterialFailure(result.status, result.lower, result.upper);
     *     return;
     * }
     * const double storedHeatRateDensity = result.difference / timeStep;
     * const double effectiveCapacity = result.meanCapacity;
     * @endcode
     * 示例中的 reportMaterialFailure 由调用方实现，timeStep 为正的物理时间步长，单位 s。
     * storedHeatRateDensity 的单位为 W/m³，冷却时为负。
     *
     * @see emberfield::thermal::EnthalpyResult
     * @see emberfield::operators::thermal::integrateEnthalpyBatch
     */
    [[nodiscard]] emberfield::thermal::EnthalpyResult
    integrateEnthalpy(const emberfield::thermal::HeatCapacityLaw& law, const emberfield::thermal::EnthalpyInput& input);
} // namespace emberfield::algorithms::thermal
