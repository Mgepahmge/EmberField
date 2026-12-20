/**
 * @file include/Core/Algorithms/Thermal/CandidateEvaluation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从当前节点温度计算一个设备批次的变物性单元贡献。
 *
 * @details 组合温度插值、表达式取样和单元积分三个设备原语。调用方负责几何、历史、
 * 材料程序和可写缓冲的准备。局部输出与诊断按原单元顺序交给后续全局装配。
 */
#pragma once
#include <Core/DataStructure/Thermal/MaterialElement.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 依次插值候选温度、取样物性并积分局部贡献。
     *
     * @details 令 B 为单元数、Q 为每单元求积点数。点数据按 e*Q+q 排列，
     * 其中 e 为批内单元下标，q 为局部点下标。插值描述、材料下标、温度、物性
     * 样本以及几何表须使用同一排列。
     *
     * @par 计算顺序
     * 1. 使用每点的全局自由度和形函数值，把本轮节点温度插值到 temperatures。
     * 2. 读取当前温度和材料表，写出各点导热率。瞬态借用已有的 history，
     *    沿旧步到当前温度求焓差及有效体积热容。
     * 3. 按 batch 的填表顺序积分，稳态写导热矩阵，瞬态另写一致容量矩阵和焓差向量。
     *
     * @par 输出与失败
     * 三个原语使用当前设备的默认流，并适时同步。结果正常返回时仍位于设备。
     * 插值与取样错误随样本传到积分状态。积分失败的单元只覆盖状态，不提交数值贡献。
     * 调用方须验证逐单元状态后再读取数值结果。
     *
     * @param[in] points 与 batch 积分表同序的插值描述。
     * @param[in] materials 与 points 同序的材料下标。
     * @param[in] laws 共享设备材料表。
     * @param[in] lawCount 材料数量。
     * @param[in] nodes 候选节点温度，单位 K。
     * @param[in] nodeCount 节点温度长度。
     * @param[in] history 同序旧步积分点温度，稳态为空。
     * @param[in] tolerance 瞬态单点焓差绝对预算，单位 J/m³，稳态忽略。
     * @param[out] temperatures 候选积分点温度工作区。
     * @param[out] samples 本轮物性样本。
     * @param[in] batch 借用几何表及 samples 同一地址的单元积分视图。
     * @param[out] output 逐单元数值贡献及状态。
     * @pre 所有数组在当前设备可读或可写，输入对默认流可见。
     * 点级缓冲覆盖 B*Q 项，单元级缓冲与 batch 形状匹配。
     * samples 是 batch.samples_ 指向的缓冲，其余写入区彼此独立且与输入分离。
     * history 非空时，瞬态的两个输出均有效且 tolerance 正有限。
     * @throws std::invalid_argument 单元积分入口发现批次形状或必需指针非法。
     * @throws CudaError CUDA 启动或同步失败，可能已写入部分工作区。
     */
    void evaluateMaterialElementBatch(const emberfield::thermal::TemperatureSample* points,
                                      const std::size_t* materials,
                                      const emberfield::thermal::MaterialSamplingLaw* laws, std::size_t lawCount,
                                      const double* nodes, std::size_t nodeCount,
                                      const emberfield::thermal::PointTemperature* history, double tolerance,
                                      emberfield::thermal::PointTemperature* temperatures,
                                      emberfield::thermal::MaterialPointSample* samples,
                                      const emberfield::thermal::MaterialElementBatchView& batch,
                                      const emberfield::thermal::MaterialElementBatchOutput& output);
} // namespace emberfield::algorithms::thermal
