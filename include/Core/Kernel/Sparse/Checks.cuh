/** @file Checks.cuh @brief 借用设备数组的自写计算核。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::kernels::checks {

    /** @brief 一线程检查一行严格列序。@tparam I CSR索引。
     * @param n 行数。@param rp 偏移。@param ci 列。@param bad 状态。
     * @pre 基础CSR合法。@note 无。@code ordered<<<grid,128>>>(n,rp,ci,bad); @endcode */
    template <CsrIndex I>
    __global__ void ordered(std::size_t n, const I* rp, const I* ci, int* bad) {
        for (auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < n;
             row += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            for (auto j = rp[row] + (rp[row] < rp[row + 1] ? 1 : 0); j < rp[row + 1]; ++j) {
                if (ci[j] <= ci[j - 1]) {
                    atomicExch(bad, 1);
                }
            }
        }
    }

    /** @brief 检查有限值。@tparam T 精度。@param n 数量。@param x 输入。@param bad 状态。
     * @pre 设备数组有效。@note 无。@code finiteKernel<<<grid,128>>>(n,x,bad); @endcode */
    template <linalg::Scalar T>
    __global__ void finiteKernel(std::size_t n, const T* x, int* bad) {
        for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            if (!isfinite(x[i])) {
                atomicExch(bad, 1);
            }
        }
    }
} // namespace emberfield::kernels::checks
