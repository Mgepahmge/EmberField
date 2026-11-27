/**
 * @file include/Core/DataStructure/Scalar.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 共享浮点类型约束，无库执行依赖。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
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
