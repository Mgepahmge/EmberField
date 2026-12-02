/**
 * @file include/Backend/Solver/Smoother/Cg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供有限迭代的 CG 平滑器。
 */
#pragma once
#include <Backend/Solver/Shared/KrylovSmoothing.cuh>

namespace emberfield {
    /** @brief CG 平滑的独立迭代配置。 */
    template <linalg::Scalar T>
    struct CgSmrOptions {
        int maxIterations_{2}; //!< 单次平滑的校正预算。
        T absoluteTolerance_{0}; //!< 真实残差达到该阈值时提前结束。
        int residualRefreshInterval_{50}; //!< 残差刷新周期。
    };

    /**
     * @brief 从当前近似解执行有限次 CG 迭代。
     * @details 矩阵须对称正定。 setup 准备矩阵资源，apply 使用 x 作为初值，达到预算时返回当前近似解。
     * 递推崩溃或出现非有限值时抛出异常，并保留外部初值。该平滑动作一般随右端改变迭代系数，
     * 组合到 AMG 时须核对外层求解器对预条件动作的要求。
     * @tparam T 实数精度。
     * @tparam I CSR 索引类型。
     * @par 使用示例
     * @code{.cpp}
     * emberfield::CgSmrOptions<double> options;
     * options.maxIterations_ = 3;
     * emberfield::CgSmoother<double> smoother(options);
     * smoother.setup(matrix);
     * smoother.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    using CgSmoother = iteration::KrylovSmoothing<T, I, CgSmrOptions<T>, PcgSolverOptions<T>>;
} // namespace emberfield
