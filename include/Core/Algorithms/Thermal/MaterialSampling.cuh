/**
 * @file include/Core/Algorithms/Thermal/MaterialSampling.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供主机积分点温度准备和热物性取样算法。
 *
 * @details 节点插值先生成按空间积分点次序排列的可复用温度缓存。
 * 材料取样在候选温度求导热率。稳态到此结束，不读取热容。
 * 瞬态才使用旧步缓存，在 C_v(T) 和 c_p(T) 的已选表示中计算蓄热焓差。
 * 两步均借用调用方的工作数组，不接管跨物理步资源。
 */
#pragma once
#include <Core/DataStructure/Thermal/MaterialSampling.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <span>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 将节点温度插值到体求积点，保留每个点的有效性。
     *
     * @details 每个积分点按对应 P1 基函数值作加权和。描述可以从单元自由度及
     * 对应积分点的基函数表建立，调用方保持其与材料列表和后续组装的次序一致。
     * 旧步缓存可在整个候选物理步复用，候选缓存可以原地重算。
     *
     * 每个描述读取前 1 至 4 项，索引须落在节点温度数组内，权重非负且有限，
     * 权重和与 1 的绝对差至多为双精度机器精度的 128 倍。单点输入非法时写入该点状态，
     * 批次继续计算。输出温度须通过状态检查后再交给取样。
     *
     * @param[in] points 按积分点次序排列的自由度与基函数值。
     * @param[in] nodalTemperatures 主机节点温度，单位 K。
     * @param[out] results 主机温度缓存，每个点写入温度及状态。
     * @pre 输出与输入独立。
     * @throws std::invalid_argument points 与 results 长度不同，输出未写入。
     */
    void interpolateMaterialTemperatures(std::span<const emberfield::thermal::TemperatureSample> points,
                                         std::span<const double> nodalTemperatures,
                                         std::span<emberfield::thermal::PointTemperature> results);

    /*!
     * @brief 用候选温度与可选旧步温度缓存生成积分点材料样本。
     *
     * @details 稳态使用空的 previous，仅计算导热率，capacity_ 可以保持零初始化。
     * 瞬态传入同序旧步缓存，根据每种材料的 capacityRepresentation_ 二选一地
     * 积分 C_v(T) 或 rho*c_p(T)。返回的温度、导热率、有效体积热容及焓差
     * 供后续组装、残差或热流计算复用。旧步缓存只作为焓差起点，候选温度仍以
     * candidate 中的记录为准。
     *
     * @par 失败路径
     * 批次形状非法时在计算前报错。各点独立返回材料下标、温度、导热率或
     * 热容的诊断。瞬态先检查候选及旧步温度记录，再检查导热率和焓差。
     * 调用方由数组下标关联空间积分点，并在使用数值前检查 failedField_。
     *
     * @param[in] laws 共享材料表，所有实际使用的表达式视图均引用主机程序。
     * @param[in] materials 每个积分点引用的材料下标，与温度缓存同序。
     * @param[in] candidate 候选温度缓存，单位 K。
     * @param[in] previous 旧步温度缓存，稳态为空。
     * @param[in] absoluteTolerance 单点焓差绝对预算，瞬态须为正有限的 J/m³。
     * @param[out] results 与 candidate 等长的逐点输出。
     * @pre 输出与输入及程序存储独立，所有借用在调用期间有效。
     * @throws std::invalid_argument 逐点数组长度不匹配，输出未写入。
     * @note previous 为空是稳态语义。非空 previous 是瞬态语义，不能用空 previous
     *       代替零焓差，也不能同时要求 C_v 和 c_p 参与同一材料点。
     *
     * @par 使用示例
     * oldPoints 在候选物理步开始时插值一次。稳态调用 sampleMaterialPoints 时传入空 previous。
     * 瞬态每轮用同一组积分点描述更新 currentPoints，容量表示由 laws 预先选定。
     * @code{.cpp}
     * emberfield::algorithms::thermal::interpolateMaterialTemperatures(points, oldNodes, oldPoints);
     * emberfield::algorithms::thermal::interpolateMaterialTemperatures(points, currentNodes, currentPoints);
     * emberfield::algorithms::thermal::sampleMaterialPoints(
     *     laws, materials, currentPoints, oldPoints, absoluteTolerance, samples);
     * for (std::size_t i = 0; i < samples.size(); ++i) {
     *     const auto& sample = samples[i];
     *     if (sample.failedField_ != emberfield::thermal::MaterialSampleField::none) {
     *         reportSampleFailure(i, materials[i], sample);
     *         return;
     *     }
     * }
     * @endcode
     * 示例中的数组已分配并按空间积分点对齐。reportSampleFailure 由调用方定义，
     * 可依据样本中的失败字段读取对应的底层状态。
     */
    void sampleMaterialPoints(std::span<const emberfield::thermal::MaterialSamplingLaw> laws,
                              std::span<const std::size_t> materials,
                              std::span<const emberfield::thermal::PointTemperature> candidate,
                              std::span<const emberfield::thermal::PointTemperature> previous, double absoluteTolerance,
                              std::span<emberfield::thermal::MaterialPointSample> results);
} // namespace emberfield::algorithms::thermal
