/** @file ThermalFields.cuh @brief 借用数组和临时空间的计算接口。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::operators::fields {
    using namespace thermal;
    /** @brief 一线程一传感器的gather/重心插值。 */
    void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature, double* out);

    /** @brief 重建一批单元；各线程拥有一个单元。 */
    void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out);

    /** @brief 逐单元Fourier运算。 */
    void fluxKernel(const double* g, const double* k, std::size_t n, double* q);

    /** @brief 逐侧求值预积分功率。 */
    void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p);

    /** @brief 分块共享内存归约，每块写一个独立部分和。 */
    void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial, std::size_t partialCount);

    /** @brief 一个线程块以网格步进归约有界区域批。 */
    void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n, RegionStatistics* result);

    /** @brief 在设备验证中间值并求Fourier，保持原两阶段表达式。
     * @param cells 样本。@param values 中间量。@param n 批长。@param flux 是否生成热流。
     * @param bad 错误标志。@pre 设备数组有效。@note 无。
     * @code checkCellValues(cells,values,n,true,bad); @endcode */
    void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux, int* bad);

    /** @brief 直接消费设备单元值和样本体积，保持旧归约树。 */
    void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                            RegionStatistics* result);

} // namespace emberfield::operators::fields
