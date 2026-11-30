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
     * @brief 原位更新x。
     * @tparam T 实数。
     * @param[in] n 长度。
     * @param[in] w 权重。
     * @param[in] d 逆对角。
     * @param[in] b 右端。
     * @param[in] a 矩阵乘积。
     * @param[out] x 输出。
     * @pre 设备地址有效且等长。
     * @note 无。
     * @code
     * update<<<g,256>>>(n,w,d,b,a,x);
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
