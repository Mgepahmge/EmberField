/**
 * @file include/Core/Algorithms/Thermal/Picard.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组织变物性 Picard 的步内迭代和终止检查。
 *
 * @details 以调用方提供的操作表达迭代顺序。算法确定预算与验收条件，
 * 操作负责更新候选、准备冻结系统并执行线性求解及松弛。
 */
#pragma once
#include <Core/DataStructure/Thermal/Picard.cuh>
#include <functional>
#include <tuple>

namespace emberfield::algorithms::thermal {
    /**
     * @struct PicardActions
     * @brief 借用本步当前候选、线性子问题及松弛操作。
     *
     * @details 三个计算动作必须绑定同一个候选工作区。evaluate_ 以 J/m³ 为单位接收
     * 单点预算，并更新当前候选的装配，给出有限非负的自由行残差与功率误差估计。
     * solveLinear_ 借用该装配结果，其参数是绝对线性残差上限，单位 W。返回元组按顺序含有
     * 线性求解报告、可选的投影后真实残差，以及实际采用的非负有限线性阈值。
     * relax_ 从通过复核的线性候选更新当前温度，布尔值表示至少一个自由节点的数值改变。
     *
     * @par 使用示例
     * 假设 evaluateCurrent、solveFrozen、updateFreeRows 和 stopRequested 是已绑定同一本步状态的动作。
     * @code{.cpp}
     * const emberfield::algorithms::thermal::PicardActions actions{
     *     evaluateCurrent,
     *     solveFrozen,
     *     updateFreeRows,
     *     stopRequested
     * };
     * const auto report = emberfield::algorithms::thermal::runPicard(
     *     actions, 1e-8, 1e-6, 50, timeStep, activeVolume);
     * @endcode
     * 回调捕获的数据须保持有效直至迭代结束。稳态传入空 timeStep。
     */
    struct PicardActions {
        std::function<emberfield::thermal::CandidateResidual(double)> evaluate_; //!< 按指定单点焓差预算评估。
        std::function<std::tuple<SolveResult<double>, std::optional<double>, double>(double)>
            solveLinear_; //!< 按给定上限求解。
        std::function<bool()> relax_; //!< 原地更新自由行，并报告实际变化。
        std::function<bool()> cancelled_; //!< 可空的取消检查。
    };

    /*!
     * @brief 使用真实残差与焓差误差估计验收当前物理步。
     *
     * @details 先评估调用方已经投影的初猜，以自由节点残差二范数 r0 确定
     * eta = max(absoluteTolerance, relativeTolerance*r0)。整个物理步沿用该阈值。
     *
     * @par 焓差预算和线性目标
     * 瞬态单点绝对焓差预算为 0.1*eta*timeStep/volume，单位 J/m³。初猜评估尚未
     * 得到 r0，以 absoluteTolerance 代替 eta。按尾数和指数分别计算乘除，最终预算须为正且有限。
     * 稳态传 0 给评估动作。冻结线性子问题最多使用 0.1*eta 作为残差阈值，
     * 并服从求解动作报告的更严格阈值。
     *
     * @par 执行与退出顺序
     * 初猜已达标时直接报告零轮收敛。每轮求解并复核冻结系统，再松弛并评估新候选。
     * 以 r <= eta 且 E <= eta-r 判断收敛，其中 r 是自由行二范数，E 是焓差功率误差估计。
     * 先判断收敛，再检查松弛更新是否停滞。计数包含已尝试但线性复核失败的子问题。
     * 可在首轮评估前、每次候选评估后及线性求解后检查取消。回调异常向上传播。
     *
     * @param[in] actions 绑定本物理步的操作，前三个回调均须有效。
     * @param[in] absoluteTolerance 正有限的绝对功率容差，单位 W。
     * @param[in] relativeTolerance 以初始自由行残差为尺度的有限相对容差，范围 [0,1)。
     * @param[in] maxIterations 正的线性子问题次数上限。
     * @param[in] timeStep 正有限的瞬态实际步长，单位 s，稳态为空。
     * @param[in] volume 正有限的活动物理体积，单位 m³，稳态忽略。
     * @return 步内终止报告。
     * @throws std::invalid_argument 容差、迭代预算、瞬态步长或体积非法。
     * @throws std::overflow_error 焓差预算或线性残差上限超出可表示范围。
     */
    [[nodiscard]] emberfield::thermal::PicardReport runPicard(const PicardActions& actions, double absoluteTolerance,
                                                              double relativeTolerance, std::size_t maxIterations,
                                                              std::optional<double> timeStep, double volume);
} // namespace emberfield::algorithms::thermal
