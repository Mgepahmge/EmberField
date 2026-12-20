/**
 * @file include/Backend/Case/Picard.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 使用候选评估器求解一个变物性物理步。
 *
 * @details 接收已准备的稳态工况或瞬态物理步。通过现有线性求解会话求解冻结系统，
 * 由 Core 的 Picard 算法控制真实残差验收。此接口返回结果供算例会话提交。
 */
#pragma once
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Thermal/LinearSystem/CandidateEvaluation.cuh>
#include <Core/DataStructure/Thermal/Picard.cuh>
#include <functional>

namespace emberfield::problem {
    /**
     * @struct PicardOptions
     * @brief 配置一个物理步的非线性验收和松弛。
     *
     * @details 首次评估得到自由行残差范数 r0 后，固定功率阈值
     * max(absoluteTolerance_, relativeTolerance_*r0)。maxIterations_ 计数冻结线性子问题，
     * 初猜评估可以直接收敛，此时计数为零。
     *
     * relaxation_ 只作用于自由节点。取 1 时采用完整线性更新，
     * 小于 1 时沿当前候选到线性解的方向缩短更新。规定温度由投影精确施加。
     */
    struct PicardOptions {
        double relativeTolerance_ = 1e-6; //!< 相对初始自由行残差的容差，有限且位于 [0,1)。
        double absoluteTolerance_ = 1e-8; //!< 正有限的绝对功率容差，单位 W。
        std::size_t maxIterations_ = 50; //!< 正的线性子问题次数上限。
        double relaxation_ = 1; //!< 固定松弛系数，范围 (0,1]。
    };

    /**
     * @struct PicardStepResult
     * @brief 保存求解报告及通过验收的候选温度。
     *
     * @details temperature_ 有值时拥有独立的设备向量，可以移动到已接受状态。
     * 停滞、达到迭代上限、线性失败和取消时，该字段为空，仍可读取 report_ 中已取得的诊断。
     * 收敛时评估器可另行借出同一温度的物性样本及未消元残差。借用在下一次评估开始时失效，
     * 返回温度的存储仍由结果对象独立持有。
     */
    struct PicardStepResult {
        thermal::PicardReport report_; //!< 步内终止诊断。
        std::optional<Vector<double>> temperature_; //!< 仅收敛时拥有全局候选温度。
    };

    /*!
     * @brief 复用候选评估及现有线性求解器，完成一整个 Picard 步。
     *
     * @details 求解在初猜的私有副本上进行。先精确投影本步规定温度，然后从该温度
     * 插值、取样并装配。第一次评估用于确定非线性阈值及检查零轮收敛。需要继续时，
     * 直接使用这次装配构造第一个冻结线性系统。
     *
     * @par 线性子问题与更新
     * 按原线性配置选择算法、预条件器及初猜策略，每轮重新绑定当前冻结矩阵。
     * 线性目标取原配置对本轮右端适用的阈值与外层功率阈值的 10% 中较小者。
     * 线性求解报告收敛后，精确写回规定温度，并用实际冻结矩阵重新验证线性残差。
     * 检查通过才松弛更新自由节点，再按新温度重算真实残差。瞬态同时检查实际焓差求积误差。
     *
     * @par 返回与生命周期
     * 只有通过非线性验收的结果随返回值交出温度所有权。此时 evaluation 保留对应样本和反力，
     * 调用方可在再次评估前读取，并自行提交温度及物理时间。失败状态下仍可读取终止报告。
     * 材料、装配和设备异常向上传播。取消在准备前及线性子问题或候选评估之间读取，
     * 已提交的设备运算会正常结束。
     *
     * @param[in,out] evaluation 已准备当前物理步的候选评估器。
     * @param[in] initial 初始全局温度，瞬态通常为已接受旧步温度。
     * @param[in] dofs 与 evaluation 一致的规定温度下标。
     * @param[in] prescribed 与 evaluation 一致的规定温度。
     * @param[in] linear 线性求解方法、预条件、初猜及容差。
     * @param[in] options 非线性求解设置。
     * @param[in] cancelled 可选的取消检查，在主机同步检查点调用。
     * @param[in,out] observer 可空的线性求解观察者。
     * @return 终止报告及可选的收敛温度。
     * @pre 设备温度使用评估器所在设备的 Global 存储。约束数组与评估器准备时使用的数组一致。
     * 观察者及回调借用的数据在整个调用期间存活。同一评估器的操作须串行执行。
     * @throws emberfield::systems::CandidateAssemblyError 材料取样或单元积分失败。
     * @throws std::invalid_argument 配置、初值或约束非法。
     * @throws std::overflow_error 焓差预算、系统组合或候选数值检查失败。
     * @throws CudaError CUDA 分配或执行失败。
     *
     * @par 使用示例
     * steady 已用稳态工况准备。这里在评估器仍持有成功候选时读取反力，并接管温度向量。
     * @code{.cpp}
     * emberfield::problem::PicardOptions options;
     * options.relaxation_ = 0.8;
     * auto result = emberfield::problem::solvePicardStep(
     *     steady, initial, dofs, prescribed, linear, options);
     * if (result.temperature_) {
     *     const auto& reactions = steady.residual();
     *     consumeReactions(reactions, dofs);
     *     acceptedTemperature = std::move(*result.temperature_);
     * }
     * @endcode
     * 瞬态用带实际步长和旧温度的评估器，通常直接以上一接受温度作为初猜。
     * @code{.cpp}
     * const emberfield::systems::CandidateHistory history{acceptedTemperature, timeStep};
     * emberfield::systems::CandidateEvaluation transient(
     *     plan, cells, materials, convection, load, dofs, prescribed, history);
     * auto result = emberfield::problem::solvePicardStep(
     *     transient, acceptedTemperature, dofs, prescribed, linear, options, cancelled);
     * if (result.temperature_) {
     *     acceptedTemperature = std::move(*result.temperature_);
     *     acceptedTime += timeStep;
     * }
     * @endcode
     * 两个示例分别使用已准备的设备数据，consumeReactions 和 cancelled 由调用方定义。
     */
    [[nodiscard]] PicardStepResult solvePicardStep(systems::CandidateEvaluation& evaluation,
                                                   const Vector<double>& initial, std::span<const std::uint64_t> dofs,
                                                   std::span<const double> prescribed, const LinearOptions& linear,
                                                   const PicardOptions& options = {},
                                                   const std::function<bool()>& cancelled = {},
                                                   IterationObserver<double>* observer = nullptr);
} // namespace emberfield::problem
