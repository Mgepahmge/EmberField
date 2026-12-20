/**
 * @file include/Core/DataStructure/Thermal/CandidateResidual.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义变物性候选的真实残差判定量。
 *
 * @details 用同一功率单位保存自由行失衡及焓差求积误差估计，供 Picard 上层判定。
 */
#pragma once

namespace emberfield::thermal {
    /**
     * @struct CandidateResidual
     * @brief 保存收敛判断使用的两个功率量。
     *
     * @details freeNorm_ 取全长未消元功率残差在自由自由度上的二范数。
     * 受约束行在计算范数时置零，全约束时该值为零。
     * enthalpyPowerError_ 汇总瞬态各单元按物理权重缩放的焓差绝对误差估计，
     * 再除以实际步长。两项均为有限非负值。上层可用两者之和与功率阈值比较，
     * 误差值的精度取决于积分点求积误差估计。
     */
    struct CandidateResidual {
        double freeNorm_; //!< 未消元真实残差在自由节点上的二范数，单位 W。
        double enthalpyPowerError_; //!< 加权焓差误差估计除以步长，单位 W，稳态为零。
    };
} // namespace emberfield::thermal
