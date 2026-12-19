/**
 * @file include/Core/Operators/Sparse/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在设备上规约对角缩放 CSR 的最大绝对行和。
 *
 * @details 借用系数和已准备的逆对角，返回一个主机标量。临时规约空间只在本次调用期间保留。
 */
#pragma once

namespace emberfield::operators::sparse {
    /*!
     * @brief 从单精度设备系数规约 D⁻¹A 的最大绝对行和。
     *
+     * @details 通过 CUB 最大值规约消费惰性行和。每行对全部存储系数取绝对值、乘该行的逆对角，
     * 以 double 累加。操作只分配规约临时空间和一个设备输出标量，回读该标量后返回。
     *
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] offsets 借用的规范设备 CSR 行偏移。
     * @param[in] wide 为 true 时解释为 64 位有符号偏移，否则为 32 位。
     * @param[in] values 借用的设备 CSR 数值。
     * @param[in] inverse 借用的设备正对角倒数。
     * @pre 当前设备与输入相同。行偏移含 rows + 1 项并覆盖有效系数，逆对角含 rows 项。
     * @pre 所有输入已就绪，系数有限且逆对角为有限正数。
     * @return 主机端的双精度最大绝对行和。行和溢出时返回正无穷，由算法层处理。
     * @throws CudaError 设备分配、规约或回读失败。
     */
    double scaledAbsoluteRowMaximum(int rows, const void* offsets, bool wide, const float* values,
                                    const float* inverse);
    /*!
     * @brief 从双精度设备系数规约 D⁻¹A 的最大绝对行和。
     *
     * @details 规约和标量回读流程与单精度重载一致。wide 只选择偏移的表示方式，
     * 规约元素数仍是 rows。输入数组在函数返回前保持有效。
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] offsets 借用的规范设备 CSR 行偏移。
     * @param[in] wide 为 true 时解释为 64 位有符号偏移，否则为 32 位。
     * @param[in] values 借用的设备 CSR 数值。
     * @param[in] inverse 借用的设备正对角倒数。
     * @pre 设备、数组和数值条件与单精度重载一致。
     * @return 主机端的双精度最大绝对行和。行和溢出时返回正无穷。
     * @throws CudaError 设备分配、规约或回读失败。
     */
    double scaledAbsoluteRowMaximum(int rows, const void* offsets, bool wide, const double* values,
                                    const double* inverse);
} // namespace emberfield::operators::sparse
