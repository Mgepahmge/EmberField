/**
 * @file include/Core/Kernel/Reduction/Functors.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 归并设备动作。
 *
 * @details 设备函数由对应 Operator 配置并启动，调用方按接口准备设备存储。
 */

/**
 * @namespace emberfield::kernels::reduction
 * @brief 提供设备规约所需的函数或执行接口。
 */

#pragma once
namespace emberfield::kernels::reduction {
    /**
     * @struct emberfield::kernels::reduction::Sum
     * @brief 求和归并。
     * @code
     * auto s=Sum{}(1.,2.);
     * @endcode
     */
    struct Sum {
        /*!
         * @brief 加法。
         * @param[in] a 左值。
         * @param[in] b 右值。
         * @pre 无。
         * @return 和。
         * @code
         * auto v=Sum{}(a,b);
         * @endcode
         */
        __host__ __device__ double operator()(double a, double b) const { return a + b; }
    };
    /**
     * @struct emberfield::kernels::reduction::Maximum
     * @brief 最大值归并。
     * @code
     * auto m=Maximum{}(1.,2.);
     * @endcode
     */
    struct Maximum {
        /*!
         * @brief 比较。
         * @param[in] a 左值。
         * @param[in] b 右值。
         * @pre 有限。
         * @return 大者。
         * @code
         * auto v=Maximum{}(a,b);
         * @endcode
         */
        __host__ __device__ double operator()(double a, double b) const { return a > b ? a : b; }
    };
} // namespace emberfield::kernels::reduction
