/** @file Scalar.cuh @brief 共享浮点类型约束，无库执行依赖。 */
#pragma once
#include <concepts>
namespace emberfield::linalg {
    /** @brief CUDA数学路径支持的实数类型。 */
    template <class T>
    concept Scalar = std::same_as<T, float> || std::same_as<T, double>;
} // namespace emberfield::linalg
