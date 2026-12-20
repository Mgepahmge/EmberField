/**
 * @file include/Core/Algorithms/Thermal/CandidateResidual.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 形成变物性候选的空间矩阵和未消元真实残差。
 *
 * @details 调用方管理稀疏结构、设备向量及乘法计划。本文件按计算顺序组合空间矩阵，
 * 形成热功率失衡，并将自由行范数与焓差误差估计分别返回。
 */
#pragma once
#include <Core/DataStructure/Thermal/CandidateResidual.cuh>
#include <Core/Operators/Vector/Iteration.cuh>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 在固定稀疏模式中写入导热与对流矩阵之和。
     *
     * @details 对同一 CSR 槽逐项求和，保留空间矩阵的索引数组及数值地址，
     * 以便继续使用已经绑定该矩阵的 SpMV 资源。同步检查设备数值标志后返回。
     *
     * @param[in] conductivity 本轮装配得到的导热矩阵，单位 W/K。
     * @param[in] convection 本物理步固定的对流矩阵，单位 W/K。
     * @param[out] spatial 接收两矩阵之和，数值失败时内容可能已被覆盖。
     * @pre 三矩阵模式逐项一致，数值数组彼此独立且位于当前设备。
     * @throws std::overflow_error 合并结果非有限。
     * @throws CudaError 设备启动或状态回读失败。
     */
    void combineCandidateSpatial(const CsrMatrix<double, std::int64_t>& conductivity,
                                 const CsrMatrix<double, std::int64_t>& convection,
                                 CsrMatrix<double, std::int64_t>& spatial);

    /*!
     * @brief 计算当前候选的真实残差和两个功率判定量。
     *
     * @details 计算 `R = (K + D) * T - f`，瞬态再加入 `S / dt`。
     * T 和 K 对应同一候选，D 和 f 是本物理步固定数据，S 是按实际焓差装配的节点向量。
     *
     * @par 设备执行与自由行投影
     * 1. 通过借入的 SpMV 将空间矩阵乘积写入 full。
     * 2. 校验温度有限且非负，约束位置的温度须精确等于规定值。逐节点更新 full，
     *    同时向 free 写入自由行残差和约束行的零值。
     * 3. 检查设备状态，求 free 的二范数。全约束时其范数为零，full 仍保留全部反力。
     *
     * @par 焓差误差与失败边界
     * 瞬态将本轮加权绝对误差估计除以实际步长，得到同为 W 的另一判定量。
     * 该估计与残差范数按值分别返回，接受阈值由上层管理。稳态的误差量为零。
     * 发生失败时 full 和 free 可能已经写入，调用方应丢弃此次工作区内容。
     *
     * @param[in,out] operations 借用当前空间矩阵的乘法与向量原语。
     * @param[in] temperature 当前候选温度。
     * @param[in] load 本步固定热载荷。
     * @param[in] storage 全局有向焓差，稳态为空。
     * @param[in] timeStep 瞬态实际时间步长，单位 s，稳态忽略。
     * @param[in] enthalpyError 全局加权焓差绝对误差估计，单位 J，稳态忽略。
     * @param[in] mask 当前设备上的全长约束掩码。
     * @param[in] prescribed 当前设备上的全长规定温度表。
     * @param[out] full 保留含约束反力的全长未消元残差。
     * @param[out] free 自由行工作区，约束位置置零。
     * @return 自由节点残差范数及焓差功率误差估计。
     * @pre 所有数据匹配同一设备和全局编号，输出独立。瞬态步长正有限。
     * @throws std::overflow_error 温度非有限、为负、不满足规定值，或残差及误差估计非有限。
     * @throws std::invalid_argument 借用的 SpMV 或范数操作发现存储、尺寸、设备或别名不匹配。
     * @throws CudaError CUDA 执行或状态回读失败。
     */
    [[nodiscard]] emberfield::thermal::CandidateResidual evaluateCandidateResidual(
        operators::IterationOperations<double, std::int64_t>& operations, const Vector<double>& temperature,
        const Vector<double>& load, const Vector<double>* storage, double timeStep, double enthalpyError,
        const unsigned char* mask, const double* prescribed, Vector<double>& full, Vector<double>& free);
} // namespace emberfield::algorithms::thermal
