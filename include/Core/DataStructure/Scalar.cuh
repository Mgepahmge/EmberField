/**
 * @file include/Core/DataStructure/Scalar.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义线性代数所支持的实数标量约束。
 *
 * @details 精度概念限定为 float 与 double，用来约束 C++ 模板与 CUDA 库标量类型之间的接口。
 */
#pragma once
#include <concepts>
namespace emberfield::linalg {
    /**
     * @brief CUDA数学路径支持的实数类型。
     */
    template <class T>
    concept Scalar = std::same_as<T, float> || std::same_as<T, double>;
} // namespace emberfield::linalg
