/** @file Checks.cuh @brief 借用设备数组的启动接口，不分配资源。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::operators::checks {

    /** @brief 一线程检查一行严格列序。@tparam I CSR索引。
     * @param n 行数。@param rp 偏移。@param ci 列。@param bad 状态。
     * @pre 基础CSR合法。@note 无。@code ordered(n,rp,ci,bad); @endcode */
    template <CsrIndex I>
    void ordered(std::size_t n, const I* rp, const I* ci, int* bad);

    /** @brief 检查有限值。@tparam T 精度。@param n 数量。@param x 输入。@param bad 状态。
     * @pre 设备数组有效。@note 无。@code finiteKernel(n,x,bad); @endcode */
    template <linalg::Scalar T>
    void finiteKernel(std::size_t n, const T* x, int* bad);

} // namespace emberfield::operators::checks
