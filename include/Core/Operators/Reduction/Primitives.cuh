/**
 * @file include/Core/Operators/Reduction/Primitives.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装设备扫描、排序和规约的执行入口。
 *
 * @details
 * 原语支持先查询临时字节数再在已分配工作区内运行。输入输出的对齐、有效项数、设备和完成同步由相应上层调用路径协调。
 */
/**
 * @namespace emberfield::operators::reduction
 * @brief 提供设备规约所需的函数或执行接口。
 */

#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>

namespace emberfield::operators::reduction {
    /*!
     * @brief 在设备上计算 int 排他前缀和。
     *
     * @details out[i] 为 i 之前所有输入项之和，首项为零。例如对 {2,1,0} 得到
     * {0,2,3}，末端零哨兵可用于取得原有效项总量。先传空 scratch
     * 查询字节数，准备设备缓冲后再以相同规模执行。执行使用默认流，工作区及数组保持有效直到完成。
     *
     * @param[in] scratch 可空的借用设备工作区。
     * @param[in,out] bytes 查询时接收所需字节数，执行时提供可用容量。
     * @param[in] in n 项设备输入。
     * @param[out] out n 项设备前缀和。
     * @param[in] n 非负项数。
     * @pre 计数及各前缀和能用 int 表示。
     * @return CUB 返回的 CUDA 状态。
     *
     * @code{.cpp}
     * std::size_t bytes = 0;
     * device::check(exclusiveSum(nullptr, bytes, counts, offsets, n));
     * CudaBuffer<std::byte> workspace(bytes);
     * device::check(exclusiveSum(workspace.deviceData(), bytes, counts, offsets, n));
     * device::check(cudaStreamSynchronize(nullptr));
     * @endcode
     */
    cudaError_t exclusiveSum(void* scratch, std::size_t& bytes, const int* in, int* out, int n);
    /*!
     * @brief 在设备上计算 size_t 包含式前缀和。
     *
     * @details out[i] 包括当前位置的输入。例如局部 CSR 提取将第 i 行计数写在 i+1，从 {0,2,1,1} 原位扫描得到
     * {0,2,3,4}。先以空工作区查询，再提供足量设备暂存执行。输入输出可以是同一地址，调用者负责容量与默认流依赖。
     *
     * @param[in] scratch 可空的设备工作区。
     * @param[in,out] bytes 查询所需字节数或提供执行容量。
     * @param[in] in n 项设备计数。
     * @param[out] out n 项设备前缀和，可与 in 完全同址。
     * @param[in] n 扫描项数。
     * @pre 各前缀和可由 size_t 表示，数组完全同址或互不交叠。
     * @return CUB 返回的 CUDA 状态。
     */
    cudaError_t inclusiveSum(void* scratch, std::size_t& bytes, const std::size_t* in, std::size_t* out, std::size_t n);
    /*!
     * @brief 按照选定键位范围排序设备键值对。
     *
     * @details 以 CUB 基数排序比较无符号键的 [beginBit,endBit)
     * 位，值随对应键移动。稳定排序保留选定位相同的条目次序，方便后续合并相邻的重复坐标。调用方选择覆盖有效编码位的区间，先查询再执行。执行写入独立输出数组并使用默认流。
     *
     * @param[in] scratch 可空的设备工作区。
     * @param[in,out] bytes 查询需求或执行容量。
     * @param[in] inKeys 原始无符号键。
     * @param[out] outKeys 排序后的键。
     * @param[in] inValues 与输入键同序的数值。
     * @param[out] outValues 与输出键同序的数值。
     * @param[in] n 键值对数。
     * @param[in] beginBit 纳入比较的起始位。
     * @param[in] endBit 位区间的排他终点。
     * @pre 0≤beginBit≤endBit≤64，设备数组容量至少为 n，输入与输出区互不交叠。
     * @return CUB 返回的 CUDA 状态。
     */
    cudaError_t sortPairs(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                          unsigned long long* outKeys, const double* inValues, double* outValues, int n, int beginBit,
                          int endBit);
    /*!
     * @brief 规约相邻相等键并写出设备端分组数量。
     *
     * @details 执行调用者已准备的设备批次或数据分组。
     *
     * @par 分组和数值组合
     * 仅相邻的完整键相等时合并为一组。上层先排序以集中同键条目。maximum
     * 为真选最大值，适用于多个细边映射到同一粗边的情况，否则累加数值，例如合并同一粗矩阵坐标的贡献。浮点和依赖规约顺序，有限性由上层负责。
     *
     * @par 工作区与输出
     * 查询阶段传空 scratch，取得执行所需字节数。执行阶段借用足够的设备暂存并在默认流提交。输出键值区按最坏情况预留 n
     * 项，完成后仅前 count 项属于结果。count 是设备地址，主机读取实际长度前须等待操作完成。
     *
     * @param[in] scratch 可空的借用设备工作区。
     * @param[in,out] bytes 查询时写入所需字节数，执行时提供已有容量。
     * @param[in] inKeys 已使相同键连续的设备键序列。
     * @param[out] outKeys 每组的代表键。
     * @param[in] inValues 对应输入数值。
     * @param[out] outValues 每组的规约数值。
     * @param[out] count 单个设备整数，接收分组数。
     * @param[in] maximum 选择最大值或求和。
     * @param[in] n 输入项数。
     * @pre 输入输出与工作区满足 CUB 的设备和存储约定。
     * @return CUB 返回的 CUDA 状态。
     */
    cudaError_t reduceByKey(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                            unsigned long long* outKeys, const double* inValues, double* outValues, int* count,
                            bool maximum, int n);
} // namespace emberfield::operators::reduction
