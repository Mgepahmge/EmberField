/**
 * @file include/Core/Kernel/Sparse/Checks.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 CSR 模式和数值检查 kernel。
 *
 * @details
 * 提供已具备合法存储的稀疏结构顺序检查和实数数组有限性检查。这些设备操作可共享同一个失败状态字，由调用方统一清零并在完成后读取。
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
     * @brief 检查有效 CSR 的各行是否按列号严格升序排列。
     *
     * @details 线程以网格步长分配行，从非空行第二个条目开始逐项与前一个列号比较。降序和重复都会将状态置
     * 1，空行和单项行直接通过。调用前使用存储层契约保证偏移、列范围及容量有效。阶段只确认顺序，供上层决定是否可复用结构或需要排序去重。
     *
     * @tparam I 满足 CsrIndex 的设备结构索引类型。
     * @param[in] n CSR 行数。
     * @param[in] rp 长度为 n+1 的有效设备偏移。
     * @param[in] ci 有效的设备列索引数组。
     * @param[in,out] bad 检查前清零，失败时原子置 1。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 检查设备实数数组是否含有 NaN 或无穷。
     *
     * @details
     * 线程以网格步长覆盖所有条目，发现非有限值时原子置位。状态可被同一次工作流中的多次检查共享，由调用方统一清零并等待设备完成后读取。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] n 数组长度。
     * @param[in] x 待检查的设备数值。
     * @param[in,out] bad 可写设备状态，发现非有限值时置 1。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
