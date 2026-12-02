/**
 * @file include/Core/DataStructure/Solver/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 CG 与 BiCGStab 迭代选项。
 *
 * @details 选项包含迭代预算、相对和绝对容差及真实残差刷新配置。具体求解器准备时检查选项，再由 Core 算法采用相应阈值。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
namespace emberfield {
    /**
     * @struct emberfield::PcgSolverOptions
     * @brief 保存 CG 的收敛容差、迭代上限及残差刷新周期。
     */
    template <linalg::Scalar T>
    struct PcgSolverOptions {
        int maxIterations_{1000}; //!< 最大迭代数，零表示仅检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 相对右端项范数的容差。
        T absoluteTolerance_{0}; //!< 绝对残差容差。
        int residualRefreshInterval_{50}; //!< 真实残差刷新并重启方向的周期，必须为正。
    };
    /**
     * @struct emberfield::BiCgStabSolverOptions
     * @brief 保存 BiCGStab 的收敛容差、迭代上限及残差刷新周期。
     */
    template <linalg::Scalar T>
    struct BiCgStabSolverOptions {
        int maxIterations_{1000}; //!< 最大迭代数，零表示仅检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 相对右端项二范数的容差。
        T absoluteTolerance_{0}; //!< 绝对残差容差。
        int residualRefreshInterval_{50}; //!< 真实残差刷新并重启递推的间隔。
    };

    template <linalg::Scalar T>
    using CgOptions = PcgSolverOptions<T>; //!< 兼容已有 CG 调用。

    template <linalg::Scalar T>
    using BiCgStabOptions = BiCgStabSolverOptions<T>; //!< 兼容已有 BiCGStab 调用。

    /**
     * @struct emberfield::RichardsonSolverOptions
     * @brief 控制预条件 Richardson 的停止阈值、迭代预算和外层松弛。
     */
    template <linalg::Scalar T>
    struct RichardsonSolverOptions {
        int maxIterations_{1000}; //!< 最大校正次数，零表示只检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 相对右端项范数的阈值。
        T absoluteTolerance_{0}; //!< 绝对残差阈值。
        T omega_{1}; //!< 乘在预条件校正量上的有限正权重。
    };
} // namespace emberfield
