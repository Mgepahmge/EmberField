/**
 * @file include/Core/Kernel/Sparse/Checks.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 CSR 模式和数值检查 kernel。
 *
 * @details 设备线程检查行内严格有序性及浮点数的有限性。失败写到调用方提供的标志，计算完成后由上层进行同步和异常转换。
 */
/**
 * @namespace emberfield::kernels::checks
 * @brief 检查 CSR 行内排序和系数的有限性。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::kernels::checks {

    /*!
     * @brief 一线程检查一行严格列序。
     *
     * @tparam I CSR索引。
     * @param[in] n 行数。
     *
     * @param[in] rp 偏移。
     *
     * @param[in] ci 列。
     *
     * @param[in] bad 状态。
     * @pre 基础CSR合法。
     *
     * @note 无。
     *
     * @code
     * ordered<<<grid,128>>>(n,rp,ci,bad);
     * @endcode
     */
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

    /*!
     * @brief 检查有限值。
     *
     * @tparam T 精度。
     *
     * @param[in] n 数量。
     *
     * @param[in] x 输入。
     *
     * @param[in] bad 状态。
     * @pre 设备数组有效。
     *
     * @note 无。
     *
     * @code
     * finiteKernel<<<grid,128>>>(n,x,bad);
     * @endcode
     */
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
