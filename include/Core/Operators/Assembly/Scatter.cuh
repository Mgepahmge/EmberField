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
     * @brief 一个目标线程顺序归约局部条目。
     *
     * @details 按每个目标槽对应的有序来源段读取局部贡献，从旧全局值开始逐项加和，并写到独立的候选空间。
     *
     * 候选和全局值是两个缓冲区。调用方清零状态字，验证所有候选后再调用提交操作。 调用方负责在消费设备结果之前完成同步。
     *
     * @param[out] n 目标数。
     * @param[out] targets 目标槽。
     * @param[in] offsets 贡献分段。
     * @param[in] sources 原始局部下标。
     * @param[in] input 输入。
     * @param[in] old 旧全局值。
     * @param[out] next 候选目标值。
     * @param[in,out] error 错误状态。
     * @pre 数组有效。
     * @note 写候选，无返回。
     * @code
     * reduce(n, targets, offsets, sources, input, old, next, error);
     * @endcode
     */
    void reduce(std::size_t n, const Index* targets, const std::size_t* offsets, const std::size_t* sources,
                const double* input, const double* old, double* next, int* error);

    /*!
     * @brief 提交已检查目标候选。
     *
     * @details 以互异目标槽为索引，将已通过验证的候选写入全局矩阵或向量。
     *
     * 每个目标只出现一次。候选计算、状态校验和提交通常由同一组装调用按顺序组织。 调用方负责在消费设备结果之前完成同步。
     *
     * @param[out] n 目标数。
     *
     * @param[out] targets 目标槽。
     *
     * @param[in] next 候选。
     * @param[out] output 输出。
     *
     * @pre 候选全部有限。
     *
     * @note 原位写，无返回。
     * @code
     * commit(n, targets, next, output);
     * @endcode
     */
    void commit(std::size_t n, const Index* targets, const double* next, double* output);

} // namespace emberfield::operators::assembly
