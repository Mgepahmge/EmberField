/** @file Options.cuh @brief 迭代算法配置值，无执行资源。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
namespace emberfield {
    template <linalg::Scalar T>
    struct CgOptions {
        int maxIterations_{1000}; ///< 最大迭代数，零表示仅检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5) : T(1e-8)}; ///< 相对右端项范数的容差。
        T absoluteTolerance_{0}; ///< 绝对残差容差。
        int residualRefreshInterval_{50}; ///< 真实残差刷新并重启方向的周期，必须为正。
    };
    template <linalg::Scalar T>
    struct BiCgStabOptions {
        int maxIterations_{1000}; ///< 最大迭代数，零表示仅检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5) : T(1e-8)}; ///< 相对右端项二范数的容差。
        T absoluteTolerance_{0}; ///< 绝对残差容差。
        int residualRefreshInterval_{50}; ///< 真实残差刷新并重启递推的间隔。
    };
} // namespace emberfield
