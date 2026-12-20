/**
 * @file include/Core/DataStructure/Scalar.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义求解器和线性代数接口共用的实数精度约束。
 *
 * @details Scalar 用于为矩阵运算、迭代求解和残差报告选择受支持的标量类型。CUDA 数学库封装也据此选择相应精度的实现。
 */
#pragma once
#include <concepts>

namespace emberfield::linalg {
    /**
     * @brief 限定矩阵、向量和求解器模板的计算精度。
     *
     * @details 按类型同一性检查 T，接受 float 和 double。带 cv 限定的浮点类型、引用和其他可转换类型
     * 均在支持范围之外。通用 CUDA 存储使用 BufferElement 约束自身的元素类型。
     *
     * @tparam T 待检查的标量类型。
     */
    template <class T>
    concept Scalar = std::same_as<T, float> || std::same_as<T, double>;
} // namespace emberfield::linalg
