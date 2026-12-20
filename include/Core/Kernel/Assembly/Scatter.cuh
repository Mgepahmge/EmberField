/**
 * @file include/Core/Kernel/Assembly/Scatter.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备端散布归约和条件提交 kernel。
 *
 * @details 有限元散布分两个阶段。reduce 读取已有全局值及按目标分组的局部贡献，
 * 按组内原始顺序组装候选值，并用一个设备状态字报告非有限结果。
 * 调用方检查整批状态后，通过 commit 更新指定的矩阵值或载荷槽。
 * 分组映射、候选与状态存储均由上层提供。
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
     * @brief 按目标槽归约有限元局部贡献，并写入独立候选缓冲区。
     *
     * @details 目标表和来源分段由上层符号准备生成。矩阵和载荷共用这套表示，目标分别为 CSR 数值槽或全局向量分量。
     *
     * @par 线程分工与累加顺序
     * 1. 线程从全局线性编号出发，以整个网格的线程数为步长处理目标组。
     * 2. 对第 i 组先读取 old[targets[i]]，从该槽已有的全局值继续累加。
     * 3. 遍历半开区间 [offsets[i], offsets[i+1])，依次从 input[sources[j]] 取局部贡献。
     *    准备阶段对目标作稳定分组，组内顺序沿用原局部条目表，浮点加法由同一线程按该顺序执行。
     * 4. 将最后的累加值写到 next[i]。next 按目标组编号存放，长度为目标数。
     *
     * @par 数值状态与发布
     * 每次相加后检查当前加数及累加值的有限性。任一线程发现非有限值，
     * 通过 atomicExch 将共享状态置为 1，并继续计算自己的目标组。
     * 即使状态为 1，候选槽也会写入。上层在同一执行序列中清零状态、提交计算并读取状态，
     * 只有检查成功才启动 commit。原全局值在整个候选阶段保持可用。
     *
     * @par 分组示例
     * 若局部条目的目标依次为 {4,1,4}，稳定分组可得到 targets={1,4}、
     * offsets={0,1,3} 和 sources={1,0,2}。
     * next[0] 从 old[1] 加上 input[1]，next[1] 从 old[4] 依次加上 input[0] 和 input[2]。
     * 检查成功后，commit 将两项候选分别写回全局槽 1 和槽 4。
     *
     * @par 计算开销
     * 设 m 为来源索引数，设备工作量为 O(n+m)。各目标独立并行，单目标耗时随其来源段长度增长。
     * 候选区需要 n 个 double，状态区需要一个 int，均由调用方提供。
     *
     * @param[in] n 唯一目标槽的数量。
     * @param[in] targets 长度为 n 的目标槽号，槽号在 old 的范围内。
     * @param[in] offsets 长度为 n+1 的分段边界，首项为零，末项为来源数。
     * @param[in] sources 按组排列的局部条目下标，组内保持预定顺序。
     * @param[in] input 按局部条目顺序保存的设备数值。
     * @param[in] old 保存当前全局数值的设备数组。
     * @param[out] next 按组写入的 n 个候选值。
     * @param[in,out] error 调用方清零的单个设备状态字，出错时置为 1。
     * @pre 对每个有效目标提供非空来源段，所有偏移与索引有效。可写区互相独立且与输入无交叠。
     * @note 调用方负责计算完成后的状态检查及候选发布。
     *
     * @see emberfield::kernels::assembly::commit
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
     * @brief 将已验证的散布候选写回各自的全局槽。
     *
     * @details 以网格步长分配目标组，按 output[targets[i]]=next[i] 完成发布。
     * 每组只写一个槽。目标槽互异，使每个全局位置由唯一线程写入，可直接赋值。
     * 其余全局槽保持原值。
     *
     * @par 调用顺序
     * 先完成 reduce，再由调用方确认数值状态为零，随后提交同一批目标和候选。
     * commit 直接消费 next，有限性与索引有效性由前序校验及准备阶段保证。
     * 工作量为 O(n)，借用的候选与目标数组须保留到设备写回完成。
     *
     * @param[in] n 本次写回的目标数。
     * @param[in] targets n 个互异且有效的全局槽号。
     * @param[in] next 来自同一次 reduce 且已验证的 n 个候选值。
     * @param[out] output 全局数值数组，仅覆盖 targets 指定的位置。
     * @pre 候选计算已经完成且检查成功，输入与输出存储独立。
     * @note 写回完成后即可将全局矩阵数值或载荷向量交给下一阶段。
     *
     * @see emberfield::kernels::assembly::reduce
     */
    __global__ void commit(std::size_t n, const Index* targets, const double* next, double* output) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            output[targets[i]] = next[i];
        }
    }
} // namespace emberfield::kernels::assembly
