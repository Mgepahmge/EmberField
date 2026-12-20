/**
 * @file include/Core/Operators/Thermal/Enthalpy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装主机与设备共用的焓差求积原语。
 *
 * @details 主机原语传递单点输入给共享求积实现。批量原语负责当前设备上的
 * CUDA 启动配置、默认流同步和运行错误检查。整个批次借用调用方准备的设备存储。
 */
#pragma once
#include <Core/DataStructure/Thermal/Enthalpy.cuh>

namespace emberfield::operators::thermal {
    /*!
     * @brief 执行一个积分点的焓差求积。
     *
     * @details 在调用线程执行共享的分段求积实现，并按值返回本点结果。
     * 适合算法层的单点计算及与 CUDA 批量结果对照。调用结束后仍由调用方管理程序存储。
     *
     * @param[in] law 包含主机程序视图、热容换算乘数及有效温区。
     * @param[in] input 温度端点及焓差绝对误差预算。
     * @pre 视图引用已准备的程序，底层数组可由主机读取，在调用期间有效且只读。
     * @return 单点焓差、有效体积热容、误差估计及逐点状态。
     * @see emberfield::algorithms::thermal::integrateEnthalpy
     */
    [[nodiscard]] emberfield::thermal::EnthalpyResult
    integrateEnthalpy(const emberfield::thermal::HeatCapacityLaw& law, const emberfield::thermal::EnthalpyInput& input);

    /*!
     * @brief 在当前 CUDA 设备同步计算一批积分点的焓差。
     *
     * @details 第 i 个输出由 laws[i] 与 inputs[i] 决定。同一批次可混用不同材料，
     * 属于同一材料的记录可借用同一份设备表达式。核函数采用网格步幅逐点求积，
     * 按输入下标写回结果，任一点的数值失败由该点的状态记录。
     *
     * @par 存储、同步与结果检查
     * 调用方预先分配三个数组并上传表达式。入口在当前设备的默认流上启动，
     * 检查启动状态并同步该流。成功返回后，输出仍位于设备端，可供后续设备计算，
     * 或由调用方回读。返回前不汇总逐点状态，使用数值字段前须检查对应的状态。
     * 零点批次直接返回，数组指针可为空。
     *
     * @param[in] laws 设备材料视图数组。视图内的程序指针须由当前设备读取。
     * @param[in] inputs 设备温度及误差预算数组，与 laws 按相同的积分点次序排列。
     * @param[out] results 接收 count 个设备结果，每个记录均包含本点状态。
     * @param[in] count 批次所含积分点数。
     * @pre 非空批次的各数组长度至少为 count，输入对默认流可见，输出不与输入或程序重叠，
     * 借用的存储保持有效至调用完成。
     * @throws CudaError 启动或同步失败，此时输出可能不完整。
     *
     * @par 使用示例
     * 假设 deviceLaw 是借用已上传程序的材料记录。以下示例对同一材料的两个不同积分点求积。
     * @code{.cpp}
     * const std::array laws{deviceLaw, deviceLaw};
     * const std::array<emberfield::thermal::EnthalpyInput, 2> inputs{{
     *     {300.0, 325.0, 1e-6},
     *     {325.0, 310.0, 1e-6}
     * }};
     * using emberfield::CudaBuffer;
     * using emberfield::thermal::EnthalpyInput;
     * using emberfield::thermal::EnthalpyResult;
     * using emberfield::thermal::EnthalpyStatus;
     * using emberfield::thermal::HeatCapacityLaw;
     * CudaBuffer<HeatCapacityLaw> deviceLaws{std::span<const HeatCapacityLaw>(laws)};
     * CudaBuffer<EnthalpyInput> deviceInputs{std::span<const EnthalpyInput>(inputs)};
     * CudaBuffer<EnthalpyResult> deviceResults(inputs.size());
     * integrateEnthalpyBatch(deviceLaws.deviceData(), deviceInputs.deviceData(),
     *                        deviceResults.deviceData(), inputs.size());
     * std::array<EnthalpyResult, inputs.size()> results{};
     * deviceResults.copyToHost(results);
     * for (std::size_t i = 0; i < results.size(); ++i) {
     *     const auto& result = results[i];
     *     if (result.status != EnthalpyStatus::ok) {
     *         reportMaterialFailure(i, result.status, result.lower, result.upper);
     *     }
     * }
     * @endcode
     * 示例中的 reportMaterialFailure 由调用方提供。deviceLaw 借用的表达式存储
     * 至少应保留至 integrateEnthalpyBatch 返回。
     */
    void integrateEnthalpyBatch(const emberfield::thermal::HeatCapacityLaw* laws,
                                const emberfield::thermal::EnthalpyInput* inputs,
                                emberfield::thermal::EnthalpyResult* results, std::size_t count);
} // namespace emberfield::operators::thermal
