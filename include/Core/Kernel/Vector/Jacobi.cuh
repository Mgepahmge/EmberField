/**
 * @file include/Core/Kernel/Vector/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 逐元素松弛更新的设备实现，不包含host资源管理。
 *
 * @details 设备函数由对应 Operator 配置并启动，调用方按接口准备设备存储。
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
