/**
 * @file include/Backend/Case/System.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 检查热系统的连通分量并提供稳态及后向 Euler 工厂。
 *
 * @details 使用组装计划的连通分量和载荷识别
 * Dirichlet、正对流及正容量锚点。分量净载荷用来区分未锚定系统的温度不唯一与右端不相容。
 *
 * 系统工厂在上述准备检查后调用 Thermal 层组装或消元。固定时间步入口将参数判据和终点裁切交给 Core。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Core/DataStructure/Thermal/ComponentCheck.cuh>
#include <Core/DataStructure/Thermal/Time.cuh>
#include <limits>
/**
 * @brief 组合热模型与独立线性系统操作。 */
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::SolvabilityReport
     * @brief 分量诊断集合。
     * @code{.cpp}
     * auto r = checkThermalSolvability(model);
     * @endcode
     */
    struct SolvabilityReport {
        std::vector<ComponentCheck> components_; //!< 每个分量的实际诊断。
        /*!
         * @brief 查询全部分量是否锚定，无参数无额外前提。
         * @return 非空且每分量被锚定。
         * @code{.cpp}
         * if (r.canBuildSystem()) {
         *     run();
         * }
         * @endcode
         */
        [[nodiscard]] bool canBuildSystem() const noexcept;
    };
    /*!
     * @brief 按活动自由度连通分量诊断线性系统可解性。
     *
     * @details
     * 根据符号计划的连通分量标明规定温度及正对流是否提供锚点，并将容量项作为瞬态锚定信息。下载已有全局载荷，把每个分量的代数和与绝对载荷和交给
     * Core 检查平衡。
     *
     * 该报告用于区分温度不唯一与载荷不相容，不能作为一般矩阵正定性的证明。静态检查面向不含时间依赖场的组装模型。
     * @param[in] model 完整组装模型。
     * @param[in] relativeTolerance 非负有限相对平衡容差。
     * @param[in] absoluteTolerance 非负有限绝对功率容差。
     * @pre 当前设备与模型一致。
     * @return 按分量列出锚定与净功率，不修改模型。
     * @throws std::invalid_argument 容差错误；资源和CUDA异常传播。
     *
     * @code{.cpp}
     * auto r = checkThermalSolvability(m);
     * @endcode
     */
    [[nodiscard]] SolvabilityReport checkThermalSolvability(const AssembledThermalModel& model,
                                                            double relativeTolerance = 128 *
                                                                std::numeric_limits<double>::epsilon(),
                                                            double absoluteTolerance = 0);
    /*!
     * @brief 验证锚点并施加稳态规定温度。
     *
     * @details
     * 先检查模型是稳态且各热分量具有锚点，再验证全局空间矩阵和载荷。按约束 DOF 调用消元，生成求解器可使用矩阵和右端。
     *
     * 原组装模型保持未消元形式，仍可用于之后的热平衡评估。未锚定分量的异常区分纯 Neumann 平衡而不唯一和非平衡不相容。
     * @param[in] model 稳态模型。
     * @pre 当前设备匹配。
     * @return 可直接交给求解器的全维系统。
     * @throws std::invalid_argument 分析类型错误；domain_error 未锚定；数值和资源异常传播。
     *
     * @code{.cpp}
     * auto s = buildThermalSteadySystem(m);
     * @endcode
     */
    [[nodiscard]] systems::LinearSystem buildThermalSteadySystem(const AssembledThermalModel& model);
    /*!
     * @brief 基于已接受的温度历史构造静态系数瞬态系统。
     *
     * @details
     * 要求容量存在，检查锚点及历史温度与空间、规定值相容。使用实际时间步长生成后向 Euler
     * 矩阵和历史载荷，再对本步规定值作消元。
     *
     * 历史温度由调用者持有。返回系统可以独立传给求解器，新温度何时成为历史由上层会话决定。
     * @param[in] model 瞬态模型。
     * @param[in] previous 全部DOF上一时刻绝对温度。
     * @param[in] actualTimeStep 当前实际步长。
     * @pre previous有限非负并满足常值温度约束，global同设备；不等同求解器初猜。
     * @return A=S+M/dt以及完整历史项修正后的b。
     * @throws std::invalid_argument 类型、历史场或步长错误；数值/资源异常传播。
     *
     * @code{.cpp}
     * auto s = buildThermalStepSystem(m, previous, step.duration_);
     * @endcode
     */
    [[nodiscard]] systems::LinearSystem buildThermalStepSystem(const AssembledThermalModel& model,
                                                               const Vector<double>& previous, double actualTimeStep);
    /*!
     * @brief 计算下一实际区间，不预分配全时间序列。
     *
     * @details
     * 用绝对起点与整数步号计算名义终点，避免连续加步长造成累计漂移。末段截到终点；名义终点与最终时间仅相差浮点舍入量时，允许将该小余量吸收到同一步。
     *
     * 调用者维护当前已接受时刻和步数。该固定步长入口不接收时变事件表；需按事件切步时使用 ThermalTimeCursor。
     *
     * @throws std::invalid_argument 时间配置、当前时刻或已完成计数越界。
     * @throws std::length_error 尚未到终点而步数已达上限。
     * @throws std::overflow_error 浮点运算后的终点无法严格前进。
     *
     * @param[in] options 合法时间参数。
     * @param[in] current 当前时间。
     * @param[in] completedSteps 已完成步数。
     * @pre current位于闭区间，调用者串行维护状态。
     * @return 到终点nullopt，否则下一正区间。
     * @throws std::invalid_argument 非法参数；length_error 超步数；overflow_error 浮点无法推进。
     * @code{.cpp}
     * auto s = nextTimeStep(t, current, completed);
     * @endcode
     */
    [[nodiscard]] std::optional<TimeStep> nextTimeStep(const TimeOptions& options, double current,
                                                       std::size_t completedSteps);
} // namespace emberfield::problem
