/**
 * @file include/Core/DataStructure/Thermal/Picard.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 Picard 步内求解报告。
 *
 * @details 记录非线性终止状态、最后一次候选评估，以及最近一次冻结系统的线性诊断。
 */
#pragma once
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <Core/DataStructure/Thermal/CandidateResidual.cuh>
#include <cstddef>
#include <optional>

namespace emberfield::thermal {
    /**
     * @enum PicardStatus
     * @brief 区分正常收敛、提前终止和数值失败。
     *
     * @details 停滞检查发生在真实残差验收之后。线性失败包含求解器返回失败
     * 和线性解投影后超出阈值两种情况。材料和设备异常沿调用链传播。
     */
    enum class PicardStatus {
        converged, //!< 真实残差加焓差误差估计满足阈值。
        stalled, //!< 自由节点未改变，且残差与焓差误差之和仍超限。
        iterationLimit, //!< 线性子问题次数已达上限。
        linearFailure, //!< 线性求解或投影后的残差复核失败。
        cancelled //!< 调用方在步内检查点取消。
    };

    /**
     * @struct PicardReport
     * @brief 保存一个候选物理步的求解诊断。
     *
     * @details threshold_ 为固定的非线性功率阈值，单位 W。residual_ 对应最近一次完成
     * 评估的候选，线性子问题若在更新候选前退出，此字段仍描述更新前温度。
     * linear_ 记录求解器本身的退出状态。即使该状态是 Converged，
     * 投影后的复核值仍可能导致外层返回 linearFailure。
     *
     * 初猜直接收敛时 iterations_ 为零，两个线性诊断均为空。
     * 首次评估前取消时 residual_ 为空。线性求解未收敛时无法取得该轮的投影复核值。
     */
    struct PicardReport {
        PicardStatus status_; //!< 终止原因。
        std::size_t iterations_; //!< 已尝试的线性子问题数。
        double threshold_; //!< 首次评估后确定的外层功率阈值，评估前取消时为零。
        std::optional<CandidateResidual> residual_; //!< 最近一次完整候选评估。
        std::optional<SolveResult<double>> linear_; //!< 最近一个线性子问题的报告。
        std::optional<double> checkedLinearResidual_; //!< 最近一个线性子问题投影后的残差。
    };
} // namespace emberfield::thermal
