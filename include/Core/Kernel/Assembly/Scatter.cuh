/**
 * @file include/Core/Kernel/Assembly/Scatter.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备端散布归约和条件提交 kernel。
 *
 * @details 线程按目标槽读取稳定排好的输入分组，计算候选新值并记录失败。单独的提交 kernel 只消费已通过检查的结果。
 */
/**
 * @namespace emberfield::kernels
 * @brief 实现由 Operator 启动的 CUDA 设备计算。
 */
/**
 * @namespace emberfield::kernels::assembly
 * @brief 执行有限元局部数据向全局稀疏结构的散射。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::kernels::assembly {
    using Index = std::int64_t;
    /*!
     * @brief 一个目标线程顺序归约局部条目。
     *
     * @details 按每个目标槽对应的有序来源段读取局部贡献，从旧全局值开始逐项加和，并写到独立的候选空间。
     *
     * 候选和全局值是两个缓冲区。调用方清零状态字，验证所有候选后再调用提交操作。
     *
     * @param[in] n 目标数。
     * @param[in] targets 目标槽。
     * @param[in] offsets 贡献分段。
     * @param[in] sources 原始局部下标。
     * @param[in] input 输入。
     * @param[in] old 旧全局值。
     * @param[out] next 候选目标值。
     * @param[in,out] error 错误状态。
     * @pre 数组有效。
     * @note 写候选，无返回。
     * @code
     * reduce<<<grid,128>>>(n, targets, offsets, sources, input, old, next, error);
     * @endcode
     */
    __global__ void reduce(std::size_t n, const Index* targets, const std::size_t* offsets, const std::size_t* sources,
                           const double* input, const double* old, double* next, int* error) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            double value = old[targets[i]];
            for (auto j = offsets[i]; j < offsets[i + 1]; ++j) {
                const double x = input[sources[j]];
                value += x;
                if (!isfinite(x) || !isfinite(value)) {
                    atomicExch(error, 1);
                }
            }
            next[i] = value;
        }
    }

    /*!
     * @brief 提交已检查目标候选。
     *
     * @details 以互异目标槽为索引，将已通过验证的候选写入全局矩阵或向量。
     *
     * 每个目标只出现一次。候选计算、状态校验和提交通常由同一组装调用按顺序组织。
     *
     * @param[in] n 目标数。
     *
     * @param[in] targets 目标槽。
     *
     * @param[in] next 候选。
     * @param[out] output 输出。
     *
     * @pre 候选全部有限。
     *
     * @note 原位写，无返回。
     * @code
     * commit<<<grid,128>>>(n, targets, next, output);
     * @endcode
     */
    __global__ void commit(std::size_t n, const Index* targets, const double* next, double* output) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            output[targets[i]] = next[i];
        }
    }
} // namespace emberfield::kernels::assembly
