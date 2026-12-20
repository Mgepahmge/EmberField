/**
 * @file include/Core/Operators/Sparse/Checks.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动 CSR 列序与数值有限性检查。
 *
 * @details 设备检查按元素类型或索引宽度派发。非空任务以 128 线程的块提交到默认流，
 * 设备核用网格步长覆盖输入。空任务跳过启动，保留状态字。
 * 调用方提供并初始化状态字，检查启动状态并在主机读取前等待完成。
 * 各入口借用的缓冲区须能由当前设备访问，容量满足参数布局，写入区与只读输入独立。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace emberfield::operators::checks {

    /*!
     * @brief 检查有效 CSR 的各行是否按列号严格升序排列。
     *
     * @details 根据索引宽度派发，检查合法 CSR 行中的列号严格递增。偏移与列范围由存储检查负责。发现重复或失序会将 bad 置
     * 1。
     *
     * @param[in] n CSR 行数。
     * @param[in] rp 长度为 n+1 的有效设备偏移。
     * @param[in] ci 有效的设备列索引数组。
     * @param[in,out] bad 检查前清零，失败时原子置 1。
     */
    void ordered(std::size_t n, const std::int32_t* rp, const std::int32_t* ci, int* bad);
    /*!
     * @brief 64 位索引重载，沿用同名入口的布局及执行约定。
     * @see ordered(std::size_t, const std::int32_t*, const std::int32_t*, int*)
     */
    void ordered(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, int* bad);

    /*!
     * @brief 检查设备实数数组是否含有 NaN 或无穷。
     *
     * @details 根据浮点精度派发，逐项检查是否为有限值。标志可在同一流程中与其他检查共享。
     *
     * @param[in] n 数组长度。
     * @param[in] x 待检查的设备数值。
     * @param[in,out] bad 可写设备状态，发现非有限值时置 1。
     */
    void finiteKernel(std::size_t n, const float* x, int* bad);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see finiteKernel(std::size_t, const float*, int*)
     */
    void finiteKernel(std::size_t n, const double* x, int* bad);

} // namespace emberfield::operators::checks
