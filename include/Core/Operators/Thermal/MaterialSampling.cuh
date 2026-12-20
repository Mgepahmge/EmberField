/**
 * @file include/Core/Operators/Thermal/MaterialSampling.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供单点原语和 CUDA 批量积分点取样入口。
 *
 * @details 温度插值与材料取样分别提供主机和设备入口。材料取样的稳态调用
 * 只生成导热率，瞬态调用根据材料选择生成 C_v(T) 或 rho*c_p(T) 的焓差样本。
 */
#pragma once
#include <Core/DataStructure/Thermal/MaterialSampling.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>

namespace emberfield::operators::thermal {
    /*!
     * @brief 在调用线程插值一个积分点温度。
     * @param[in] point 已准备的插值描述。
     * @param[in] nodalTemperatures 主机节点温度数组。
     * @param[in] nodeCount 节点数量。
     * @return 温度和插值状态。
     */
    [[nodiscard]] emberfield::thermal::PointTemperature
    interpolateMaterialTemperature(const emberfield::thermal::TemperatureSample& point, const double* nodalTemperatures,
                                   std::size_t nodeCount);

    /*!
     * @brief 在调用线程计算一个积分点的材料属性。
     * @param[in] laws 主机材料表，包含已准备的主机程序视图。
     * @param[in] lawCount 材料数。
     * @param[in] material 该点的材料下标。
     * @param[in] candidate 候选温度记录。
     * @param[in] previous 旧步温度记录，稳态为空。
     * @param[in] absoluteTolerance 焓差预算，单位 J/m³，稳态忽略。
     * @return 材料样本与逐点诊断。
     * @note previous 为空并不计算任何热容。非空时只计算 MaterialSamplingLaw
     *       选中的一种热容表示。
     */
    [[nodiscard]] emberfield::thermal::MaterialPointSample
    sampleMaterialPoint(const emberfield::thermal::MaterialSamplingLaw* laws, std::size_t lawCount,
                        std::size_t material, emberfield::thermal::PointTemperature candidate,
                        const emberfield::thermal::PointTemperature* previous, double absoluteTolerance);

    /*!
     * @brief 在当前 CUDA 设备生成一批积分点温度缓存。
     *
     * @details 默认流同步后，输出可直接传给设备物性取样。旧步与候选温度可以
     * 写入不同的输出缓冲，从而在多轮取样中只更新候选温度。该入口本身不读取材料
     * 热容，因此稳态和瞬态使用同一套温度缓存生成流程。
     *
     * @param[in] points count 条设备插值描述。
     * @param[in] nodalTemperatures 节点温度设备数组，单位 K。
     * @param[in] nodeCount 节点温度数组长度。
     * @param[out] results count 条设备温度记录，与 points 同序。
     * @param[in] count 积分点数，为零时直接返回。
     * @pre 数组在当前设备可读或可写，输入已对默认流可见，输出与输入独立。
     * @throws CudaError 启动或同步失败，输出可能不完整。
     */
    void interpolateMaterialTemperaturesBatch(const emberfield::thermal::TemperatureSample* points,
                                              const double* nodalTemperatures, std::size_t nodeCount,
                                              emberfield::thermal::PointTemperature* results, std::size_t count);

    /*!
     * @brief 在当前 CUDA 设备计算一批积分点材料属性。
     *
     * @details 材料表在多个点之间共享，每点通过索引选材。在默认流上同步返回，
     * 输出仍驻留在设备。数值失败写入各点状态，其他点继续计算。调用方须检查状态后使用样本。
     *
     * @param[in] laws 含已上传程序视图的共享设备材料表。
     * @param[in] lawCount 材料表长度。
     * @param[in] materials count 个逐点材料下标。
     * @param[in] candidate count 条候选积分点温度记录。
     * @param[in] previous count 条旧步积分点温度记录，稳态为空指针。
     * @param[in] absoluteTolerance 各点统一的焓差绝对预算，单位 J/m³，稳态忽略。
     * @param[out] results count 条结果，按输入顺序覆盖。
     * @param[in] count 积分点数，为零时直接返回。
     * @pre 数组及借用的公式存储在当前设备有效，输入内容对默认流可见，输出与输入独立。
     * @throws CudaError 启动或同步失败，输出可能不完整。
     * @note previous 为空时为稳态语义。previous 非空时为瞬态语义，
     *       每个材料独立选择一种容量表示。同批的不同材料可以采用不同表示。
     *
     * @par 使用示例
     * 假设设备指针已准备且指向当前设备，各数组按同一批空间积分点排序。
     * 瞬态物理步开始时准备一次 previous，后续每轮只需更新 candidate。
     * @code{.cpp}
     * using namespace emberfield::operators::thermal;
     * interpolateMaterialTemperaturesBatch(points, oldNodes, nodeCount, previous, pointCount);
     * interpolateMaterialTemperaturesBatch(points, currentNodes, nodeCount, candidate, pointCount);
     * sampleMaterialPointsBatch(laws, lawCount, materialIds, candidate, previous,
     *                           absoluteTolerance, results, pointCount);
     * @endcode
     * 稳态直接插值 candidate，并以 nullptr 传入 previous。调用方保留设备材料表及其
     * 程序存储，直到取样返回，并在后续设备计算或主机回读时检查逐点状态。
     */
    void sampleMaterialPointsBatch(const emberfield::thermal::MaterialSamplingLaw* laws, std::size_t lawCount,
                                   const std::size_t* materials, const emberfield::thermal::PointTemperature* candidate,
                                   const emberfield::thermal::PointTemperature* previous, double absoluteTolerance,
                                   emberfield::thermal::MaterialPointSample* results, std::size_t count);
} // namespace emberfield::operators::thermal
