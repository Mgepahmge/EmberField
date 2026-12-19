/**
 * @file include/Core/Kernel/Vector/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 融合 Chebyshev 方向与近似解的逐点更新。
 *
 * @details 接收已完成的矩阵乘积或已预条件的残差。核在同一设备遍历中更新方向和近似解，
 * 由 Operator 层负责设置启动范围、检查 CUDA 状态和完成同步。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <cuda_runtime.h>

namespace emberfield::kernels::vector {
    /*!
     * @brief 以每个线程一个自由度的方式融合更新方向和近似解。
     *
     * @details 若 inverse 非空，先计算 z_i = inverse_i*(input_i − product_i)。
     * 此时 input 保存右端，product 保存更新前的 Ax。若 inverse 为空，直接取 z_i = input_i。
     * 接着计算 p_i ← alpha*z_i + beta*p_i，并执行 x_i ← x_i + p_i。
     * beta 为零时旧方向无需初始化，首轮因此可直接覆盖方向工作区。
     *
     * @par 执行与存储
     * 一维网格覆盖自由度，末块越界线程直接跳过。各线程只访问对应下标，无需线程间协作。
     * 对角缩放路径在同一线程内消费残差分量，无需把单独的缩放残差向量写回设备内存。
     * 启动者负责准备输入、保证流依赖和处理 CUDA 错误，数值有限性由上层按策略检查。
     *
     * @tparam T 设备向量及系数精度。
     * @param[in] n 向量长度。
     * @param[in] alpha 当前预条件残差的系数。
     * @param[in] beta 旧方向的系数。为零时不读取旧方向。
     * @param[in] input 预条件残差，或对角缩放路径中的右端。
     * @param[in] inverse 可空逆对角，非空时启用对角缩放。
     * @param[in] product 对角缩放路径中的旧解乘积，其余情况为空。
     * @param[in,out] direction 旧方向及本轮更新。
     * @param[in,out] x 本轮近似解。
     * @pre n 为非负数，启动范围覆盖 n 项。有效数组在当前设备上且至少有 n 项。
     * @pre inverse 与 product 成对提供或均为空。direction 和 x 相互独立且与输入不重叠。
     *
     * @code{.cpp}
     * // n 为正，product 已保存旧解的矩阵乘积。首轮直接覆盖 direction。
     * const auto blocks = (static_cast<unsigned>(n) + 255u) / 256u;
     * chebyshevUpdate<<<blocks, 256, 0, stream>>>(n, alpha, 0.0, rhs, inverse, product, direction, x);
     * // 示例使用 double 向量，调用方在消费输出前等待 stream 完成。
     * @endcode
     */
    template <linalg::Scalar T>
    __global__ void chebyshevUpdate(int n, T alpha, T beta, const T* input, const T* inverse, const T* product,
                                    T* direction, T* x) {
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < static_cast<unsigned>(n)) {
            const T z = inverse ? inverse[i] * (input[i] - product[i]) : input[i];
            const T next = alpha * z + (beta == T(0) ? T(0) : beta * direction[i]);
            direction[i] = next;
            x[i] += next;
        }
    }
} // namespace emberfield::kernels::vector
