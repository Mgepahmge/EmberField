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
     * @brief 保存一条按外流为正约定计算的边界功率。
     */
    struct BoundaryPower {
        std::string id_; //!< 自然条件id；整体反力为空。
        std::string kind_; //!< flux/convection/temperature。
        double powerOutW_{}; //!< 正为向外。
    };

    /**
     * @struct emberfield::problem::HeatBalanceReport
     * @brief 保存一个状态的储能、功率分解和热平衡判定。
     *
     * @details 功率统一以 W 表示，边界正值表示离开活动域，体源正值表示输入，
     * 储能功率正值表示储能增加。自然边界明细沿声明顺序排列，规定温度边界反力汇总为一项。
     *
     * @par 字段可用性
     * 非初态的平衡误差为储能功率加各项外流再减体源功率。
     * 判定将绝对误差与由 EnergyOptions 确定的容差比较，报告 passed 或 warning。
     * 初态可以报告已知储能和自然边界功率，平衡误差和容差留空，状态为 unavailable。
     * 关闭诊断时状态保持 disabled。空可选值表示该项未提供，数值零表示该项已计算且为零。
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
     * @brief 保存有类型、量名和单位的一条监测结果。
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
     * @brief 汇总一次温度场后处理调用的结果。
     *
     * @details minimumK_ 和 maximumK_ 描述活动域温度范围。energy_ 保存独立的热平衡报告，
     * monitors_ 保存定义所请求的监测值。同一个区域监测可能产生多条统计记录。
     * snapshot_ 仅在请求保存场时持有一份独立快照。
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
     * @brief 保存一个初态、已接受求解或失败尝试的记录。
     *
     * @details 运行方用 kind_ 与 status_ 表达处理阶段和结果。
     * 瞬态初态使用步号 0 和物理起始时刻，推进步从 1 开始。稳态记录使用步号 0。
     * time_ 和 dt_ 仅在对应量有意义时填入。
     *
     * @par 求解与接受
     * solve_ 保留实际求解的原始报告。acceptedResidual_ 只在规定温度投影及结果复核得到残差时填写。
     * 上层可通过 failedAttempt、状态和 errorCode_ 区分失败阶段。准备、求解、后处理耗时各自以秒计。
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
     * @brief 将原网格节点标签关联到全局温度自由度。
     */
    struct ResolvedNode {
        std::uint64_t nodeTag_, //!< 原网格节点标签。
            dofIndex_; //!< 节点对应的全局温度自由度号。
    };

    /**
     * @struct emberfield::problem::ResolvedPoint
     * @brief 保存测点定位到的活动单元及实际采样位置。
     */
    struct ResolvedPoint {
        std::size_t cellRow_; //!< 活动单元行。
        std::vector<double> barycentric_; //!< 单元重心权重。
        std::array<double, 3> samplePositionM_; //!< 投影后的米制坐标。
        double effectiveToleranceM_; //!< 实际定位容差。
    };

    /**
     * @struct emberfield::problem::ResolvedRegion
     * @brief 保存活动域与选定区域相交后参与统计的单元数及物理体积。
     */
    struct ResolvedRegion {
        std::size_t cellCount_; //!< 绑定后参与区域统计的活动单元数。
        double volumeM3_; //!< 区域物理体积，单位 m³，二维已计入厚度。
    };

    /**
     * @struct emberfield::problem::MonitorLocation
     * @brief 保存与监测定义标识对应的已绑定定位信息。
     */
    struct MonitorLocation {
        std::string id_; //!< 定义中的监测ID。
        std::variant<ResolvedNode, ResolvedPoint, ResolvedRegion> value_; //!< 对应监测类型的完整定位。
    };
} // namespace emberfield::problem
