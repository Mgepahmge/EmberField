/** @file Scatter.cuh @brief 借用设备数组的启动接口，不分配资源。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::operators::assembly {
    using Index = std::int64_t;
    /** @brief 一个目标线程顺序归约局部条目。@param n 目标数。@param targets 目标槽。
     * @param offsets 贡献分段。@param sources 原始局部下标。@param input 输入。
     * @param old 旧全局值。@param next 候选目标值。@param error 错误状态。@pre 数组有效。
     * @note 写候选，无返回。@code reduce(...); @endcode */
    void reduce(std::size_t n, const Index* targets, const std::size_t* offsets, const std::size_t* sources,
                const double* input, const double* old, double* next, int* error);

    /** @brief 提交已检查目标候选。@param n 目标数。@param targets 目标槽。@param next 候选。
     * @param output 输出。@pre 候选全部有限。@note 原位写，无返回。
     * @code commit(...); @endcode */
    void commit(std::size_t n, const Index* targets, const double* next, double* output);

} // namespace emberfield::operators::assembly
