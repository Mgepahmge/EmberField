/**
 * @file include/Backend/Case/ComputeLimits.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 汇总内存算例从绑定到组装的阶段配置。
 *
 * @details
 * 各阶段按自身处理的数据规模独立计量。应用可以直接构造配置，也可由 Frontend 将外部配置转换成内存值。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Case/PreparationOptions.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::CaseComputeLimits
     * @brief 分别配置绑定、温度空间、联合准备和组装。
     *
     * @details
     * prepareCase 依次使用 case_、space_ 和 preparation_。构建组装计划或运行会话时再传递
     * assembly_。同名字段可能保护不同操作，例如空间的全局自由度限额约束编号，准备阶段的自由度限额保护关联展开。
     *
     * @par 配置边界
     *
     * case_ 同时提供物理组索引、区域展开和诊断使用的限额。space_ 的 maxLocalDofs_
     * 约束全部活动行的局部自由度总数。preparation_ 同时携带几何质量阈值和条件展开计数。assembly_.limits_
     * 约束全局符号图，assembly_.gpuLimits_ 约束每批积分的数组。结果网格、监测与发布规格来自
     * CaseDefinition::output_，独立于这四组配置。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <Backend/Case/Session.cuh>
     *
     * void prepareWithLimits(const emberfield::problem::CaseDefinition& definition,
     *                        const std::shared_ptr<const emberfield::mesh::Mesh>& mesh) {
     *     using namespace emberfield::problem;
     *     CaseComputeLimits limits;
     *     limits.space_.maxGlobalDofs_ = 500000;
     *     limits.preparation_.maxDofs_ = 500000;
     *     limits.assembly_.batchElements_ = 1024;
     *
     *     const auto result = prepareCase(definition, mesh, limits);
     *     if (!result.prepared_) {
     *         return;
     *     }
     *
     *     const auto plan = buildThermalAssemblyPlan(result.prepared_, limits.assembly_);
     *     (void)plan;
     * }
     * @endcode
     */
    struct CaseComputeLimits {
        CaseLimits case_; //!< 定义校验和区域绑定预算。
        fem::SpaceLimits space_; //!< 有限元空间预算。
        PreparationOptions preparation_; //!< 几何和物理准备预算。
        ThermalAssemblyOptions assembly_; //!< 符号和设备积分预算。
    };
} // namespace emberfield::problem
