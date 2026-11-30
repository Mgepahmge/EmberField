/**
 * @file include/Backend/Case/ComputeLimits.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义内存算例在准备与数值组装阶段的资源限额。
 *
 * @details 预算约束活动规模、局部展开、诊断与批次资源的准备过程。Case 层把这些限制交给相应准备入口，Frontend
 * 可将外部配置转换为同一套内存选项。
 *
 * 各项预算按对应数据结构或工作范围计量。组合多个执行对象时，每个对象仍有自己的资源生命周期。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Case/PreparationOptions.cuh>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::CaseComputeLimits
     * @brief 按阶段约束内存算例的准备与组装，不代表进程总内存上限。
     * @code{.cpp}
     * CaseComputeLimits limits;
     * limits.assembly_.batchCells_ = 1024;
     * @endcode
     */
    struct CaseComputeLimits {
        CaseLimits case_; //!< 定义校验和区域绑定预算。
        fem::SpaceLimits space_; //!< 有限元空间预算。
        PreparationOptions preparation_; //!< 几何和物理准备预算。
        ThermalAssemblyOptions assembly_; //!< 符号和设备积分预算。
    };
} // namespace emberfield::problem
