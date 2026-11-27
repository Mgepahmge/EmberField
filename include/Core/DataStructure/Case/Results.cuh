/** @file Results.cuh @brief 数值报告、物理场和监测位置的数据协议，不含编码逻辑。 */
#pragma once
#include <Core/DataStructure/Field/Snapshot.cuh>
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <array>
#include <variant>
namespace emberfield::problem {
    /** @brief 单个边界功率。@code BoundaryPower p; @endcode */
    struct BoundaryPower {
        std::string id_; ///< 自然条件id；整体反力为空。
        std::string kind_; ///< flux/convection/temperature。
        double powerOutW_{}; ///< 正为向外。
    };
    /** @brief 热量守恒报告，缺失值不伪装成零。@code HeatBalanceReport r; @endcode */
    struct HeatBalanceReport {
        std::optional<double> storedEnergyJ_, storagePowerW_, sourcePowerW_, prescribedFluxOutW_, convectionOutW_,
            dirichletOutW_, errorW_, toleranceW_; ///< SI能量和功率。
        std::string status_{"disabled"}; ///< disabled/unavailable/passed/warning。
        std::vector<BoundaryPower> boundaries_; ///< 声明顺序的自然功率及唯一反力集合。
    };
    /** @brief 监测长表值。@code MonitorValue v; @endcode */
    struct MonitorValue {
        std::string id_, kind_, quantity_, unit_; ///< 身份、统计量和单位。
        double value_{}; ///< 有限值。
    };
    /** @brief 一个接受态的完整后处理结果。@code auto r=plan.evaluate(m,t,nullptr,{},0,{}); @endcode */
    struct ThermalFields {
        std::optional<field::FieldSnapshot> snapshot_; ///< 按需拥有的独立物理场，未保存帧时为空。
        HeatBalanceReport energy_; ///< 能量诊断。
        std::vector<MonitorValue> monitors_; ///< 顺序监测。
        double minimumK_{}, maximumK_{}; ///< 全活动极值。
    };
    /** @brief 本步求解报告，与温度快照解耦。@code StepRecord r; @endcode */
    struct StepRecord {
        std::uint64_t step_{}; ///< 初态/稳态0，推进从1。
        std::optional<double> time_, dt_; ///< 物理秒数。
        std::string kind_{"accepted"}, status_{"converged"}, errorCode_; ///< 机器状态。
        std::optional<SolveResult<double>> solve_; ///< 求解器原始报告，不丢失数值失败。
        std::optional<double> acceptedResidual_; ///< 投影后真实残差。
        double setupS_{}, solveS_{}, postprocessS_{}; ///< 非重叠阶段秒数。
    };
    /** @brief 已定位节点。@code ResolvedNode node{tag,dof}; @endcode */
    struct ResolvedNode {
        std::uint64_t nodeTag_, dofIndex_; ///< 来源标签和全局DOF。
    };
    /** @brief 已定位点及实际采样位置。@code ResolvedPoint point{}; @endcode */
    struct ResolvedPoint {
        std::size_t cellRow_; ///< 活动单元行。
        std::vector<double> barycentric_; ///< 单元重心权重。
        std::array<double, 3> samplePositionM_; ///< 投影后的米制坐标。
        double effectiveToleranceM_; ///< 实际定位容差。
    };
    /** @brief 已定位区域。@code ResolvedRegion region{count,volume}; @endcode */
    struct ResolvedRegion {
        std::size_t cellCount_;
        double volumeM3_; ///< 交集单元数和体积。
    };
    /** @brief 监测身份和类型化定位结果。@code auto location=plan.monitorLocations()[0]; @endcode */
    struct MonitorLocation {
        std::string id_; ///< 定义中的监测ID。
        std::variant<ResolvedNode, ResolvedPoint, ResolvedRegion> value_; ///< 对应监测类型的完整定位。
    };
} // namespace emberfield::problem
