/**
 * @file include/Core/DataStructure/Case/Results.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义后处理报告、功率和监测结果的数据布局。
 *
 * @details 热平衡使用可选值表达某项功率或误差是否适用，边界项目保持来源标识。监测结果及定位信息按对象类别保存，Frontend
 * 可将这些值编码为结果文件。
 */
#pragma once
#include <Core/DataStructure/Field/Snapshot.cuh>
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <array>
#include <variant>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::BoundaryPower
     * @brief 单个边界功率。
     * @code
     * BoundaryPower p;
     * @endcode
     */
    struct BoundaryPower {
        std::string id_; //!< 自然条件id；整体反力为空。
        std::string kind_; //!< flux/convection/temperature。
        double powerOutW_{}; //!< 正为向外。
    };
    /**
     * @struct emberfield::problem::HeatBalanceReport
     * @brief 热量守恒报告，缺失值不伪装成零。
     * @code
     * HeatBalanceReport r;
     * @endcode
     */
    struct HeatBalanceReport {
        std::optional<double> storedEnergyJ_, //!< 储热量，单位 J。
            storagePowerW_, //!< 储热功率，单位 W。
            sourcePowerW_, //!< 体热源功率，单位 W。
            prescribedFluxOutW_, //!< 规定向外热流功率，单位 W。
            convectionOutW_, //!< 对流向外功率，单位 W。
            dirichletOutW_, //!< 规定温度边界向外反力功率，单位 W。
            errorW_, //!< 热平衡误差，单位 W。
            toleranceW_; //!< 热平衡容差，单位 W。
        std::string status_{"disabled"}; //!< disabled/unavailable/passed/warning。
        std::vector<BoundaryPower> boundaries_; //!< 声明顺序的自然功率及唯一反力集合。
    };
    /**
     * @struct emberfield::problem::MonitorValue
     * @brief 监测长表值。
     * @code
     * MonitorValue v;
     * @endcode
     */
    struct MonitorValue {
        std::string id_, //!< 监测定义的标识。
            kind_, //!< 监测类型。
            quantity_, //!< 报告的物理量。
            unit_; //!< 报告值使用的单位。
        double value_{}; //!< 有限值。
    };
    /**
     * @struct emberfield::problem::ThermalFields
     * @brief 一个接受态的完整后处理结果。
     * @code
     * auto r=plan.evaluate(m,t,nullptr,{},0,{});
     * @endcode
     */
    struct ThermalFields {
        std::optional<field::FieldSnapshot> snapshot_; //!< 按需拥有的独立物理场，未保存帧时为空。
        HeatBalanceReport energy_; //!< 能量诊断。
        std::vector<MonitorValue> monitors_; //!< 顺序监测。
        double minimumK_{}, //!< 活动域最低温度，单位 K。
            maximumK_{}; //!< 活动域最高温度，单位 K。
    };
    /**
     * @struct emberfield::problem::StepRecord
     * @brief 本步求解报告，与温度快照解耦。
     * @code
     * StepRecord r;
     * @endcode
     */
    struct StepRecord {
        std::uint64_t step_{}; //!< 初态/稳态0，推进从1。
        std::optional<double> time_, //!< 当前物理时刻，单位秒。
            dt_; //!< 实际步长，单位秒。
        std::string kind_{"accepted"}, //!< 步记录类型，初始为已接受记录。
            status_{"converged"}, //!< 计算或复核状态，初始为收敛。
            errorCode_; //!< 失败对应的错误码。
        std::optional<SolveResult<double>> solve_; //!< 求解器原始报告，不丢失数值失败。
        std::optional<double> acceptedResidual_; //!< 投影后真实残差。
        double setupS_{}, //!< 求解准备时间，单位秒。
            solveS_{}, //!< 迭代求解时间，单位秒。
            postprocessS_{}; //!< 结果后处理时间，单位秒。
    };
    /**
     * @struct emberfield::problem::ResolvedNode
     * @brief 已定位节点。
     * @code
     * ResolvedNode node{tag,dof};
     * @endcode
     */
    struct ResolvedNode {
        std::uint64_t nodeTag_, //!< 原网格节点标签。
            dofIndex_; //!< 节点对应的全局温度自由度号。
    };
    /**
     * @struct emberfield::problem::ResolvedPoint
     * @brief 已定位点及实际采样位置。
     * @code
     * ResolvedPoint point{};
     * @endcode
     */
    struct ResolvedPoint {
        std::size_t cellRow_; //!< 活动单元行。
        std::vector<double> barycentric_; //!< 单元重心权重。
        std::array<double, 3> samplePositionM_; //!< 投影后的米制坐标。
        double effectiveToleranceM_; //!< 实际定位容差。
    };
    /**
     * @struct emberfield::problem::ResolvedRegion
     * @brief 已定位区域。
     * @code
     * ResolvedRegion region{count,volume};
     * @endcode
     */
    struct ResolvedRegion {
        std::size_t cellCount_; //!< 本快照的单元数。
        double volumeM3_; //!< 交集单元数和体积。
    };
    /**
     * @struct emberfield::problem::MonitorLocation
     * @brief 监测身份和类型化定位结果。
     * @code
     * auto location=plan.monitorLocations()[0];
     * @endcode
     */
    struct MonitorLocation {
        std::string id_; //!< 定义中的监测ID。
        std::variant<ResolvedNode, ResolvedPoint, ResolvedRegion> value_; //!< 对应监测类型的完整定位。
    };
} // namespace emberfield::problem
