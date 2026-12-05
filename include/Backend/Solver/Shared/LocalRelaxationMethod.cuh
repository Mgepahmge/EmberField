/**
 * @file include/Backend/Solver/Shared/LocalRelaxationMethod.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义分块平滑器和预条件子共用的局部动作。
 *
 * @details 枚举决定局部矩阵如何转换为校正算子。动作在准备时选定，由后续各次应用复用。
 */
#pragma once

namespace emberfield {
    /**
     * @enum LocalRelaxation
     * @brief 选择连续行块上的局部校正方法。
     *
     * @details 正向和反向 SOR 按相反行序执行固定次数的扫描，块内校正从零开始。
     * SSOR 使用对称的前后扫掠，Cholesky 使用保存的局部因子执行前代和回代。
     * 权重为 1 时，SOR 和 SSOR 分别对应 Gauss–Seidel 和对称 Gauss–Seidel。
     * SSOR 与 Cholesky 需要正对角和数值对称性，Cholesky 还检查局部因子的正有限主元。
     */
    enum class LocalRelaxation {
        ForwardSor, //!< 按块内行号正向执行 SOR。
        BackwardSor, //!< 按块内行号反向执行 SOR。
        Ssor, //!< 组合前后扫描的对称 SOR 动作。
        Cholesky //!< 使用局部 Cholesky 因子进行三角求解。
    };
} // namespace emberfield
