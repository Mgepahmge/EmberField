/**
 * @file include/Core/Kernel/Sparse/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供对角缩放 CSR 行的设备访存与逐行计算。
 *
 * @details 规约原语以惰性输入访问各行的绝对值和，无需额外存储全部行和。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <cstdint>
#include <cuda_runtime.h>

namespace emberfield::kernels::sparse {
    /**
     * @struct emberfield::kernels::sparse::ScaledAbsoluteRowSum
     * @brief 以设备函数对象提供对角缩放 CSR 的单行绝对值和。
     *
     * @details 规约按行号调用该对象。每次只遍历 offsets_[row] 至 offsets_[row + 1] 的半开区间，
     * 并把每个系数的绝对值乘本行逆对角后累加。绝对值和与列位置无关，因此只需行偏移和系数数组。
     * 每行独立计算，输入保持只读。单精度输入也先转换为 double 再相乘及累加。
     *
     * @par 数据借用
     * 对象只保存设备指针。调用方须保证规范 CSR 的行偏移单调且不越过系数数组，
     * 并使矩阵与正对角倒数的存储在整个规约完成前保持有效。
     *
     * @tparam T CSR 系数及逆对角的实数精度。
     * @tparam Offset 有符号设备 CSR 行偏移类型。
     */
    template <linalg::Scalar T, std::signed_integral Offset>
    struct ScaledAbsoluteRowSum {
        const Offset* offsets_; //!< 规范 CSR 的设备行偏移。
        const T* values_; //!< 按原行顺序存放的设备系数。
        const T* inverse_; //!< 正对角倒数，与行编号一一对应。

        /*!
         * @brief 在双精度下累加一行的缩放绝对值。
         *
         * @details 项按 CSR 存储顺序累加，包括对角条目。空行返回零。
         *
         * @param[in] row 由规约范围产生的有效行号。
         * @pre 本行系数有限，inverse_[row] 为有限正数，所借用的设备数组可由执行线程访问。
         * @return 该行的缩放绝对值和。乘积或累加溢出时返回正无穷。
         */
        __device__ double operator()(int row) const {
            const double inverse = static_cast<double>(inverse_[row]);
            double sum = 0;
            for (auto j = offsets_[row]; j < offsets_[row + 1]; ++j) {
                sum += fabs(static_cast<double>(values_[j])) * inverse;
            }
            return sum;
        }
    };
} // namespace emberfield::kernels::sparse
