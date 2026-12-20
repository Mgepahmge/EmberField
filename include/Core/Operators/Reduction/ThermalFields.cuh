/**
 * @file include/Core/Operators/Reduction/ThermalFields.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动温度、热流及边界功率的设备后处理原语。
 *
 * @details 接口接收已准备的样本、温度与可写缓冲区，按批次配置插值、梯度、热流和规约
 * kernel。非空批在默认流上以每块 256 线程提交，区域规约固定用一个块。
 * 空批跳过启动并保留输出。调用方检查启动，等待设备完成后再回读和验证结果。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>

namespace emberfield::operators::fields {
    using namespace thermal;
    /*!
     * @brief 提交设备测点温度插值。
     *
     * @details
     * 每个样本按其全局自由度查表，以预先准备的权重求和，设备输出保持测点顺序。调用方负责确认索引和权重有效，并在需要时检查结果有限性。
     *
     * @param[in] samples n 个设备测点样本，每项包含 1 到 4 个有效节点。
     * @param[in] n 测点数。
     * @param[in] temperature 按全局自由度编号存放的设备温度，单位 K。
     * @param[out] out n 个同序温度，单位 K。
     */
    void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature, double* out);

    /*!
     * @brief 提交 P1 单元温度场重建。
     *
     * @details
     * 每个单元读取节点温度，求节点极值、用体积乘节点均值求温度积分、积算形函数梯度，再用体积热容计算储能。二维样本的体积已乘厚度。输出可直接留在设备上交给检查或区域规约。
     *
     * @param[in] cells n 个预先验证的设备单元样本。
     * @param[in] n 单元数。
     * @param[in] t 全局节点温度。
     * @param[out] out 同序的 n 个单元统计。
     */
    void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out);

    /*!
     * @brief 由温度梯度提交 Fourier 热流计算。
     *
     * @details 每单元写入三个分量 q=-k*g，输出与梯度同布局，单位 W/m²。上层验证热导率和数值范围。
     *
     * @param[in] g 每单元连续三项的设备梯度。
     * @param[in] k 同序的 n 项热导率。
     * @param[in] n 单元数。
     * @param[out] q 长度为 3*n 的热流密度。
     */
    void fluxKernel(const double* g, const double* k, std::size_t n, double* q);

    /*!
     * @brief 提交逐侧外向热功率计算。
     *
     * @details
     * 对每侧求预积分常数与加权节点温度之和。边界类型、物理测度和换热参数已经反映在样本的常数和权重中。输出逐侧写回，由上层按边界定义汇总。
     *
     * @param[in] s n 个设备边界功率样本。
     * @param[in] n 侧样本数。
     * @param[in] t 全局节点温度。
     * @param[out] p n 个外向功率，单位 W。
     */
    void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p);

    /*!
     * @brief 按调用者指定的块数提交设备部分和。
     *
     * @details 每块 256 线程，以网格步长读取输入并做块内归约。ids
     * 为空时访问连续元素，否则按索引收集，重复下标重复计入。每块输出一个部分和。调用方可在默认流再次提交，使用一个块对部分和求总和。
     *
     * @par 容量和特殊情形
     * 非空输入要求 partialCount 为正且能表示为有效网格块数。该数量决定部分和设备数组长度。n
     * 为零时不会向输出写加法单位元。浮点相加顺序随块数变化，最终数值由调用方检查。
     *
     * @param[in] x 设备源数组。
     * @param[in] ids 可空的 n 项设备索引表。
     * @param[in] n 逻辑输入数。
     * @param[out] partial 每块一个部分和。
     * @param[in] partialCount 非空输入对应的块数。
     *
     * @code{.cpp}
     * // n 与 blocks 为正，partials 容纳 blocks 项。
     * sumKernel(x, ids, n, partials, blocks);
     * device::check(cudaGetLastError());
     * sumKernel(partials, nullptr, blocks, total, 1);
     * device::check(cudaGetLastError());
     * device::check(cudaStreamSynchronize(nullptr));
     * @endcode
     */
    void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial, std::size_t partialCount);

    /*!
     * @brief 使用独立体积数组提交区域统计规约。
     *
     * @details 以一个 256
     * 线程块合并单元温度极值，并分别累加温度积分、储能与体积。输入体积应与单元值同序。调用方可用总积分除以总物理体积取得平均温度，结果只有一个设备统计结构。
     *
     * @param[in] values n 个设备单元统计。
     * @param[in] volumes n 个同序的物理体积。
     * @param[in] n 单元数。
     * @param[out] result 可容纳一个统计结构的设备地址。
     */
    void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n, RegionStatistics* result);

    /*!
     * @brief 提交单元值有限性检查，并按需计算热流。
     *
     * @details 在梯度重建后执行。检查单元极值、积分、储能及梯度。flux
     * 开启时以各单元热导率计算三分量热流并检查，因此错误状态与字段写入可同时发生。调用方预先清零
     * bad，在回读状态后决定是否消费结果。
     *
     * @param[in] cells n 个同序单元样本。
     * @param[in,out] values n 个单元值，按需覆盖热流。
     * @param[in] n 单元数。
     * @param[in] flux 是否计算并检查热流。
     * @param[in,out] bad 已清零的设备标志，发现非有限值时置 1。
     */
    void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux, int* bad);

    /*!
     * @brief 直接使用设备驻留样本的体积提交区域统计规约。
     *
     * @details 以一个 256 线程块从 values 取得极值、温度积分及储能，从 cells
     * 取得体积，然后写出单一合并统计。可接续驻留梯度计算与检查，主机只需读取规约后的结构。跨批平均温度应以所有批的积分总和除以体积总和。
     *
     * @param[in] values n 个设备单元统计。
     * @param[in] cells 同序的 n 个设备几何样本。
     * @param[in] n 单元数。
     * @param[out] result 可容纳一个统计结构的设备地址。
     */
    void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                            RegionStatistics* result);

} // namespace emberfield::operators::fields
