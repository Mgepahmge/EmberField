/**
 * @file include/Core/DataStructure/Solver/SolveResult.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义迭代求解的终止状态和标量结果。
 *
 * @details 求解结束时，结果同时记录退出原因、迭代轮数与当前近似解的真实残差。
 * Backend 的参数、资源或执行异常沿调用链传播。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>

namespace emberfield {
    /**
     * @enum SolveStatus
     * @brief 描述求解在数值路径上的终止原因。
     *
     * @details 使用最终真实残差确认收敛。CG 和 BiCGStab 的终止路径会重新计算真实残差，
     * 若它已满足阈值且右端范数有限，返回 Converged。最终残差或右端范数非有限时返回 NonFinite。
     */
    enum class SolveStatus {
        Converged, //!< 真实残差在停止阈值内。
        MaxIterations, //!< 用完迭代预算后仍未达到真实残差阈值。
        Breakdown, //!< Krylov 递推的数值条件失效，例如所需分母为零。
        NonFinite //!< 右端范数、残差或递推中的关键数值为 NaN 或无穷大。
    };

    /**
     * @struct emberfield::SolveResult
     * @brief 汇总一次迭代求解结束时的状态、轮数及残差。
     *
     * @details residualNorm_ 是退出时近似解 x 对应的 ||b - A*x||₂。
     * 右端范数大于零时，relativeResidual_ 为该残差除以 ||b||₂。零右端时沿用绝对残差。
     * 非有限输入或计算也可能产生非有限报告值，消费结果时应结合 status_。
     *
     * @par 步数与近似解
     * 初值即达标或零预算可产生零轮结果。CG 和 BiCGStab 在递推中断时可能计入已经进入
     * 但未完成全部更新的轮次。Richardson 记录已执行的校正次数。Backend 通过调用方提供的
     * 解向量返回当前近似解，本报告可按值保存，供收敛判定和诊断使用。
     *
     * @tparam T 求解向量和残差报告的实数类型，支持 float 和 double。
     *
     * @par 使用示例
     * 示例接收已完成 setup 的 Backend 求解器，检查终态后交由调用方使用近似解。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/Solver.cuh>
     *
     * bool solveToTolerance(emberfield::Solver<double>& solver,
     *                       const emberfield::Vector<double>& rhs,
     *                       emberfield::Vector<double>& x) {
     *     const auto report = solver.apply(rhs, x);
     *     return report.status_ == emberfield::SolveStatus::Converged;
     * }
     * @endcode
     */
    template <linalg::Scalar T>
    struct SolveResult {
        SolveStatus status_{SolveStatus::MaxIterations}; //!< 求解终止状态，默认值为 MaxIterations。
        int iterations_{}; //!< 算法报告的轮数，初始残差检查记为零。
        T residualNorm_{}; //!< 退出时真实残差的二范数。
        T relativeResidual_{}; //!< 右端范数为正时取残差比值，否则沿用绝对残差。
    };
} // namespace emberfield
