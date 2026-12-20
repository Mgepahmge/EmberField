/**
 * @file include/Core/Kernel/Vector/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备端带权 Jacobi 的逐自由度更新。
 *
 * @details
 * 线程读取约束匹配的右端、旧乘积和逆对角，更新当步近似解。调度者负责在修正之前完成矩阵向量乘，确保同一轮采用一致的乘积。
 */
/**
 * @namespace emberfield::kernels::vector
 * @brief 执行迭代中使用的向量更新。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <cuda_runtime.h>

namespace emberfield::kernels::vector {
    /*!
     * @brief 使用已计算的矩阵乘积执行一轮加权 Jacobi 的逐点校正。
     *
     * @details 每个线程按全局线性编号访问一个自由度，编号小于 n 时执行 x_i←x_i+w*d_i*(b_i−a_i)，其中 d_i 为 A_ii
     * 的倒数，a_i 为本轮旧解的矩阵乘积。使用同一份预先计算的 A*x_old，保证在原位更新 x 时各分量均以旧解为依据。
     *
     * @par 调度与写回
     * 一维网格覆盖全部自由度，末块的越界线程通过条件跳过。调用者先完成
     * SpMV，再提交本核，保留输入工作区直到设备操作完成。核内不需要块内或块间协作，且只覆盖本线程的解分量。调用方决定松弛系数及总体迭代策略。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] n 非负自由度数。
     * @param[in] w 本轮松弛权重。
     * @param[in] d 按自由度存放的逆对角。
     * @param[in] b 当前线性系统的右端。
     * @param[in] a 矩阵与本轮旧解的乘积。
     * @param[in,out] x 进入时为旧解，写回后为本轮近似解。
     * @pre 正长度时启动范围覆盖 n 项。各数组属于当前设备且长度至少为 n，输出与只读输入不重叠。
     *
     * @code{.cpp}
     * // n 为正，product 已保存这轮旧解的矩阵乘积。
     * const auto blocks = (static_cast<unsigned>(n) + 255u) / 256u;
     * update<<<blocks, 256, 0, stream>>>(n, weight, inverse, rhs, product, x);
     * // 调用方检查启动状态，并依 stream 的完成顺序消费 x。
     * @endcode
     */
    template <linalg::Scalar T>
    __global__ void update(int n, T w, const T* d, const T* b, const T* a, T* x) {
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < static_cast<unsigned>(n)) {
            x[i] += w * d[i] * (b[i] - a[i]);
        }
    }
} // namespace emberfield::kernels::vector
