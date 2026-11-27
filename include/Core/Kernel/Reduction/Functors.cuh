/** @file Functors.cuh @brief 归并设备动作。 */
#pragma once
namespace emberfield::kernels::reduction {
    /** @brief 求和归并。@code auto s=Sum{}(1.,2.); @endcode */
    struct Sum {
        /** @brief 加法。@param a 左值。@param b 右值。@pre 无。@return 和。@code auto v=Sum{}(a,b); @endcode */
        __host__ __device__ double operator()(double a, double b) const { return a + b; }
    };
    /** @brief 最大值归并。@code auto m=Maximum{}(1.,2.); @endcode */
    struct Maximum {
        /** @brief 比较。@param a 左值。@param b 右值。@pre 有限。@return 大者。@code auto v=Maximum{}(a,b); @endcode */
        __host__ __device__ double operator()(double a, double b) const { return a > b ? a : b; }
    };
} // namespace emberfield::kernels::reduction
