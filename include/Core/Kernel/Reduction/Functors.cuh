/**
 * @file include/Core/Kernel/Reduction/Functors.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供设备规约、归并使用的运算对象。
 *
 * @details 小型可调用对象定义规约组合行为和相关数值表示，用于稀疏去重、排序或归约阶段并在设备代码内实例化。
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
