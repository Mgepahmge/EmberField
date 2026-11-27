/**
 * @file include/Core/DataStructure/Solver/SolveResult.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义SolveResult的独立接口与契约。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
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
