/** @file ComputeLimits.cuh @brief 与文件格式无关的算例计算预算。 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Case/PreparationOptions.cuh>
namespace emberfield::problem {
    /** @brief 按阶段约束内存算例的准备与组装，不代表进程总内存上限。
     * @code CaseComputeLimits limits; limits.assembly_.batchCells_=1024; @endcode */
    struct CaseComputeLimits {
        CaseLimits case_; ///< 定义校验和区域绑定预算。
        fem::SpaceLimits space_; ///< 有限元空间预算。
        PreparationOptions preparation_; ///< 几何和物理准备预算。
        ThermalAssemblyOptions assembly_; ///< 符号和设备积分预算。
    };
} // namespace emberfield::problem
