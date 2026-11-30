/**
 * @file include/Core/DataStructure/Solver/SolveResult.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义迭代求解的数值状态和终止报告。
 *
 * @details
 * 报告记录可直接复核的真实残差及步数，状态区分收敛、预算耗尽、递推中断和非有限值。程序接口失败通过异常单独传播。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
namespace emberfield {
    /**
     * @enum SolveStatus
     * @brief 标记求解终止原因。
     */
    enum class SolveStatus {
        Converged, //!< 最终真实残差满足收敛阈值。
        MaxIterations, //!< 迭代额度用尽后真实残差仍超出阈值。
        Breakdown, //!< 递推条件失效。
        NonFinite //!< 报告非有限数值。
    };
    /**
     * @struct emberfield::SolveResult
     * @brief 保存真实残差和终止原因。
     * @code
     * auto result = solver.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T>
    struct SolveResult {
        SolveStatus status_{SolveStatus::MaxIterations}; //!< 终止状态。
        int iterations_{}; //!< 已执行迭代次数。
        T residualNorm_{}; //!< 最终真实残差二范数。
        T relativeResidual_{}; //!< 相对右端项的残差；零右端项时等于绝对残差。
    };
} // namespace emberfield
