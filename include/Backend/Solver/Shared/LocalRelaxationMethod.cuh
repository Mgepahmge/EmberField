/**
 * @file include/Backend/Solver/Shared/LocalRelaxationMethod.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义分块平滑器和预条件子共用的局部动作。
 */
#pragma once

namespace emberfield {
    /**
     * @enum LocalRelaxation
     * @brief 选择每个局部块执行的固定线性动作。
     * @details 松弛因子为 1 时，SOR 和 SSOR 分别对应 GS 和 SGS。
     */
    enum class LocalRelaxation {
        ForwardSor, //!< 按块内行号正向执行 SOR。
        BackwardSor, //!< 按块内行号反向执行 SOR。
        Ssor, //!< 组合前后扫描的对称 SOR 动作。
        Cholesky //!< 使用局部 Cholesky 因子进行三角求解。
    };
} // namespace emberfield
