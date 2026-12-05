/**
 * @file include/Backend/Case/System.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 检查常量热模型的分量可解性并构造线性系统。
 *
 * @details
 * 稳态和常量瞬态入口从原始热模型形成系数矩阵及右端，再施加规定温度。时变模型使用 Temporal.cuh
 * 中接收前后时刻快照的工厂。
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
     * @brief 按符号组装的连通分量保存锚定和载荷相容性信息。
     *
     * @details
     * 稳态分量可由规定温度或正对流锚定。瞬态还有容量贡献。纯 Neumann
     * 分量即使载荷按容差相容，仍缺少唯一温度基准，工厂要求各分量均已锚定。
     *
     * 锚定条件和载荷相容性各有独立字段。检查报告可用于定位纯 Neumann
     * 分量及其净载荷，在构造系统之前区分温度不唯一和载荷不相容。
     */
    struct SolvabilityReport {
        std::vector<ComponentCheck> components_; //!< 每个分量的实际诊断。
        /*!
         * @brief 判断是否有至少一个分量且全部分量已锚定。
         * @return 满足分量锚定条件时为 true。
         */
        [[nodiscard]] bool canBuildSystem() const noexcept;
    };
    /*!
     * @brief 检查常量热模型每个连通分量的锚定与载荷相容性。
     *
     * @details
     * 从符号计划读取各自由度的分量编号，扫描正对流边界并标记其迹自由度所在分量。将设备载荷复制到主机，再联合规定温度编号、对流标记及容量存在性，计算各分量检查结果。
     *
     * 载荷相容性比较分量载荷代数和的绝对值与绝对和缩放后的容差。调用方可以区分存在常数零空间的平衡分量与载荷不相容的分量。报告供系统工厂验证锚定条件。
     *
     * @par 分量判断
     *
     * 每条正对流关联将它的全局迹自由度映射到连通分量。规定温度按约束编号标记。容量存在时，报告为各分量记录瞬态容量锚定信息。相容性使用
     * abs(净载荷) ≤ 绝对容差 + 相对容差 × 载荷绝对值之和。带锚分量的净载荷可由规定温度反力、对流或储热承担。
     *
     * @param[in] model 常量参数组装结果。
     * @param[in] relativeTolerance 非负有限的相对载荷容差。
     * @param[in] absoluteTolerance 非负有限的绝对载荷容差，单位 W。
     * @return 按符号分量编号排列的报告。
     * @throws std::invalid_argument 模型含时变参数或容差非法。
     * @throws CudaError 载荷回读失败。
     */
    [[nodiscard]] SolvabilityReport checkThermalSolvability(const AssembledThermalModel& model,
                                                            double relativeTolerance = 128 *
                                                                std::numeric_limits<double>::epsilon(),
                                                            double absoluteTolerance = 0);
    /*!
     * @brief 构造已施加规定温度的稳态系统。
     *
     * @details
     * 先要求无容量的稳态模型，再检查各连通分量是否锚定。以导热和对流的空间算子及原始载荷建立候选系统，按约束编号消元并校正右端。原始模型可继续用于热平衡检查。
     *
     * @par 消元后的系统
     *
     * 规定温度的已知列贡献从自由方程右端扣除。约束行把已知温度写入同一全局编号的解槽。系统保留完整温度向量的编号，界面可直接按原空间读取求解结果。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::optional<emberfield::systems::LinearSystem> buildAnchoredSteadySystem(
     *     const emberfield::problem::AssembledThermalModel& model) {
     *     if (model.capacity()) {
     *         return std::nullopt;
     *     }
     *
     *     const auto report = emberfield::problem::checkThermalSolvability(model);
     *     if (!report.canBuildSystem()) {
     *         return std::nullopt;
     *     }
     *
     *     return emberfield::problem::buildThermalSteadySystem(model);
     * }
     * @endcode
     *
     * @param[in] model 已组装的常量稳态模型。
     * @return 可交给求解器的设备线性系统。
     * @throws std::invalid_argument 输入携带瞬态容量或系统数据不合法。
     * @throws std::domain_error 至少一个分量未锚定。异常消息区分平衡纯 Neumann 与载荷不相容。
     * @throws std::overflow_error 消元或右端校正产生不可表示数值。
     * @throws CudaError 设备操作失败。
     */
    [[nodiscard]] systems::LinearSystem buildThermalSteadySystem(const AssembledThermalModel& model);
    /*!
     * @brief 构造常量参数瞬态模型的一步后向 Euler 系统。
     *
     * @details
     * 要求有容量的模型并执行分量检查。前态须覆盖完整温度空间，规定温度槽与常量约束相同。由实际步长 dt 形成空间矩阵与
     * M/dt 的和，以载荷加 M/dt 乘前态形成右端，随后消元施加同一组规定温度。
     *
     * @par 适用范围
     *
     * 当模型有时间表时，通过 ThermalNumericState
     * 重载分别使用起点、终点的规定温度，并在终点冻结载荷和空间矩阵。常量接口的前后约束值相同，actualTimeStep
     * 应传入实际候选跨度。
     *
     * @param[in] model 已组装的常量瞬态模型。
     * @param[in] previous 上一已接受步的全空间设备温度，单位 K。
     * @param[in] actualTimeStep 正有限实际步长，单位 s。
     * @return 已消元的候选线性系统。
     * @throws std::invalid_argument 缺少容量、模型时变、步长无效或前态与系统不相容。
     * @throws std::domain_error 分量未锚定。
     * @throws std::overflow_error 时间离散或消元的数值超出可表示范围。
     * @throws CudaError 设备操作失败。
     */
    [[nodiscard]] systems::LinearSystem buildThermalStepSystem(const AssembledThermalModel& model,
                                                               const Vector<double>& previous, double actualTimeStep);
    /*!
     * @brief 从已接受的当前位置提出固定步长方案的下一步。
     *
     * @details
     * 按配置步长推进，末步在终点截断，返回实际跨度。此入口接收调用方保存的时刻与步数，适用于固定步长。需要在时变事件处切分时使用
     * ThermalTimeCursor。
     *
     * @param[in] options 有效的分析区间、名义步长和最大步数。
     * @param[in] current 已到达的时刻，单位 s。
     * @param[in] completedSteps 已接受的步数。
     * @return 下一步的编号与区间。到达终点时为空。
     * @throws std::invalid_argument 时间选项或当前位置无效。
     * @throws std::length_error 步数预算耗尽。
     * @throws std::overflow_error 无法形成有限且严格前进的步长。
     */
    [[nodiscard]] std::optional<TimeStep> nextTimeStep(const TimeOptions& options, double current,
                                                       std::size_t completedSteps);
} // namespace emberfield::problem
