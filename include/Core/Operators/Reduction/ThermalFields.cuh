/**
 * @file include/Core/Operators/Reduction/ThermalFields.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动温度、热流及边界功率的设备后处理原语。
 *
 * @details 接口接收已准备的样本、温度与可写缓冲区，按批次配置插值、梯度、热流和规约
 * kernel。数值验证和读回由调用方组织。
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
     * @brief 对每个传感器按自由度与权重插值温度。
     *
     * @param[in] samples 长度为 n 的设备采样描述。
     * @param[in] n 采样点数。
     * @param[in] temperature 按温度自由度编号存放的设备数组。
     * @param[out] out 长度为 n 的设备温度数组。
     * @pre 每个采样描述中的自由度索引须落在 temperature 中。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature, double* out);

    /*!
     * @brief 按单元重建 P1 温度梯度、极值和体积分。
     *
     * @param[in] cells 长度为 n 的设备单元样本。
     * @param[in] n 批内单元数。
     * @param[in] t 自由度温度的设备数组。
     * @param[out] out 长度为 n 的设备单元值数组。
     * @pre 样本的维数、自由度索引和形函数梯度与温度空间一致。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out);

    /*!
     * @brief 使用 Fourier 定律计算各单元的热通量密度。
     *
     * @param[in] g 长度为 3*n 的设备梯度，按单元连续存放三分量。
     * @param[in] k 长度为 n 的设备热导率。
     * @param[in] n 单元数。
     * @param[out] q 长度为 3*n 的设备热通量密度，分量布局与 g 相同。
     * @pre 各数组均可由当前设备访问，容量符合上述布局。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void fluxKernel(const double* g, const double* k, std::size_t n, double* q);

    /*!
     * @brief 将预积分常数及温度贡献组合为逐侧功率。
     *
     * @param[in] s 长度为 n 的设备边界样本，包含常数、权重和自由度。
     * @param[in] n 边界样本数。
     * @param[in] t 全局温度自由度设备数组。
     * @param[out] p 长度为 n 的设备功率数组。
     * @pre 每个样本中的自由度索引有效。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p);

    /*!
     * @brief 用共享内存在每个线程块内归约部分和。
     *
     * @param[in] x 源设备数值数组。
     * @param[in] ids 可空的设备索引数组。为空时顺序访问 x，否则读取 ids 中的 n 个索引。
     * @param[in] n 待累加的条目数。
     * @param[out] partial 设备输出，每个线程块写一个部分和。
     * @param[in] partialCount 线程块数。n 非零时须为正，partial 容量须至少为此数。
     * @pre 所有索引有效。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial, std::size_t partialCount);

    /*!
     * @brief 把一批单元统计归约为区域极值、积分、储热量和体积。
     *
     * @param[in] values 长度为 n 的设备单元统计。
     * @param[in] volumes 长度为 n 的设备体积或面积权重。
     * @param[in] n 批内单元数。
     * @param[out] result 单个区域统计的设备输出。
     * @pre 输入输出设备数组的容量须符合上述布局。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n, RegionStatistics* result);

    /*!
     * @brief 检查单元数值，并按需填入 Fourier 热流。
     *
     * @param[in] cells 长度为 n 的设备单元样本。
     * @param[in,out] values 长度为 n 的设备单元值。启用 flux 时更新其热流字段。
     * @param[in] n 批内单元数。
     * @param[in] flux 是否按样本的热导率生成热流。
     * @param[in,out] bad 调用方初始化的设备标志，发现非有限值时置为 1。
     * @pre 样本、数值和标志均可由当前设备访问。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux, int* bad);

    /*!
     * @brief 从设备样本直接读取权重并归约区域统计。
     *
     * @param[in] values 长度为 n 的设备单元值。
     * @param[in] cells 长度为 n 的设备单元样本，提供每个单元的体积权重。
     * @param[in] n 批内单元数。
     * @param[out] result 单个区域统计的设备输出。
     * @pre 输入输出设备数组的容量须符合上述布局。
     * @note 无返回值。n 为 0 时直接返回，否则向默认流提交设备计算。调用方同步后可读取输出。
     */
    void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                            RegionStatistics* result);

} // namespace emberfield::operators::fields
