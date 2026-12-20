/**
 * @file include/Core/Operators/Assembly/Scatter.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动稀疏散布候选归约与结果提交原语。
 *
 * @details Operator 接收设备映射和分组数组并配置 kernel
 * 启动。状态同步及失败时是否继续提交由算法层根据既定的两阶段流程决定。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace emberfield::operators::assembly {
    using Index = std::int64_t;
    /*!
     * @brief 将局部贡献归约为一批待验证的全局槽候选。
     *
     * @details 第 i 组从 old[targets[i]] 开始，按 [offsets[i], offsets[i+1]) 的顺序读取 input[sources[j]]
     * 并累加，最后写入 next[i]。同一目标的浮点加法顺序由分组表决定。全局数组在此阶段保持只读。
     *
     * @par 提交与状态
     * 非空批在默认流上提交，块宽为 128，网格最多 65535 块，余下目标由核内网格步长覆盖。调用方先清零
     * error，再检查启动和设备执行状态。非有限加数或累加值将 error 置
     * 1，候选区仍可能写入。只有整批通过检查后，才用原目标表调用 commit。n 为零时跳过启动，保留状态字。
     *
     * @param[in] n 本批唯一目标数。
     * @param[in] targets n 个全局槽号。
     * @param[in] offsets n+1 个来源段边界。
     * @param[in] sources 按组排列的局部贡献下标。
     * @param[in] input 局部数值。
     * @param[in] old 全局原值。
     * @param[out] next 长度为 n 的独立候选数组。
     * @param[in,out] error 已清零的单个设备状态字。
     * @pre 来源段和目标索引有效，设备缓冲区容量符合分组布局。
     *
     * @code{.cpp}
     * // status、next 与映射均已在当前设备准备。
     * device::check(cudaMemset(status, 0, sizeof(int)));
     * reduce(n, targets, offsets, sources, input, output, next, status);
     * device::check(cudaGetLastError());
     * int failed = 0;
     * device::check(cudaMemcpy(&failed, status, sizeof(failed), cudaMemcpyDeviceToHost));
     * if (failed == 0) {
     *     commit(n, targets, next, output);
     *     device::check(cudaGetLastError());
     *     device::check(cudaStreamSynchronize(nullptr));
     * }
     * @endcode
     */
    void reduce(std::size_t n, const Index* targets, const std::size_t* offsets, const std::size_t* sources,
                const double* input, const double* old, double* next, int* error);

    /*!
     * @brief 将验证通过的散布候选写回指定的全局槽。
     *
     * @details 每组执行 output[targets[i]]=next[i]，目标表互异使各组可以独立写回。其余位置保留原值。调用者先完成 reduce
     * 并读取整批状态，再在默认流上提交写回。非空批采用 128
     * 线程的块和网格步长，空批直接返回。全局输出由同一流的后续操作消费，主机读取前须确认完成。
     *
     * @param[in] n 待写回的目标数。
     * @param[in] targets 与归约阶段一致的互异全局槽号。
     * @param[in] next 已通过检查的 n 个候选。
     * @param[out] output 待更新的全局数组。
     * @pre 候选可读、目标索引有效，且源与写回区域独立。
     */
    void commit(std::size_t n, const Index* targets, const double* next, double* output);

} // namespace emberfield::operators::assembly
