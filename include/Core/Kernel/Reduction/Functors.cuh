/**
 * @file include/Core/Kernel/Reduction/Functors.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供设备规约、归并使用的运算对象。
 *
 * @details Sum 和 Maximum 是供 CUB 按键规约调用的无状态二元运算对象。
 * 同一组键的数值采用浮点加法或最大值组合，键的分组、临时存储和输出数量由上层规约接口处理。
 */
/**
 * @namespace emberfield::kernels::reduction
 * @brief 提供设备规约所需的函数或执行接口。
 */

#pragma once

namespace emberfield::kernels::reduction {
    /**
     * @struct emberfield::kernels::reduction::Sum
     * @brief 为按键规约提供 double 加法组合操作。
     *
     * @details 无状态函数对象，可在主机和设备代码中使用。
     * 稀疏条目按键规约时，将同一键的多个数值逐次组合成一个和。
     * 浮点舍入取决于规约顺序，数值有效性由调用层检查。
     */
    struct Sum {
        /*!
         * @brief 返回两个操作数的浮点和。
         * @param[in] a 左操作数。
         * @param[in] b 右操作数。
         * @return a+b 的 double 结果。
         */
        __host__ __device__ double operator()(double a, double b) const { return a + b; }
    };

    /**
     * @struct emberfield::kernels::reduction::Maximum
     * @brief 为按键规约提供 double 最大值组合操作。
     *
     * @details 无状态函数对象，以 a>b 的比较选择两个输入中的较大值。
     * 适用于有限数值的按键最大值归约，相等时返回右操作数。
     * 由调用层提供符合数值约束的输入。
     */
    struct Maximum {
        /*!
         * @brief 返回两个有限操作数中的最大值。
         * @param[in] a 左操作数。
         * @param[in] b 右操作数。
         * @return a>b 时返回 a，否则返回 b。
         */
        __host__ __device__ double operator()(double a, double b) const { return a > b ? a : b; }
    };
} // namespace emberfield::kernels::reduction
