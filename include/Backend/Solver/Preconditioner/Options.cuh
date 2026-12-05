/**
 * @file include/Backend/Solver/Preconditioner/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中定义预条件子的参数。
 *
 * @details 各 PreOptions 配置预条件主体。前后平滑器通过独立工厂配置。
 */
#pragma once
#include <Backend/Solver/Shared/LocalRelaxationMethod.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/AmgCycle.cuh>
#include <cstddef>
#include <vector>

namespace emberfield {
    /**
     * @struct emberfield::JacobiPreOptions
     * @brief 配置 Jacobi 预条件子的主体校正。
     *
     * @details 主体校正从零初值开始，执行固定次数的带权 Jacobi 扫描。
     * 前后平滑器各自的参数由工厂保存，阶段调用次数由 SmootherFactories 控制。
     *
     * @tparam T 松弛权重的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct JacobiPreOptions {
        int sweeps_{1}; //!< 主体校正的扫描次数，至少为 1。
        T weight_{1}; //!< 有限松弛权重，取 (0, 2)，默认为 1。
    };

    /**
     * @struct emberfield::BlockRelaxationPreOptions
     * @brief 配置分块、块内求解动作和候选资源预算。
     *
     * @details 使用均匀分块时，按 blockSize_ 划分连续行，末块可缩短。提供 blockOffsets_ 时，
     * 每对相邻偏移定义一个半开行区间，首尾须覆盖整个矩阵，各块长度为 1 至 128。
     * 动作决定允许配置的扫描次数及权重。默认用权重为 1 的对称 SOR，每块执行一次完整动作。
     * 候选预算计入规范快照、块存储、工作向量及所计量的准备临时空间。
     *
     * @tparam T 松弛权重的实数精度，支持 float 和 double。
     * @see emberfield::BlockRelaxation
     */
    template <linalg::Scalar T>
    struct BlockRelaxationPreOptions {
        LocalRelaxation method_{LocalRelaxation::Ssor}; //!< 块内求解动作，默认 Ssor。
        T omega_{1}; //!< 松弛权重，默认 1。SOR 和 SSOR 取有限的 (0, 2)，Cholesky 取 1。
        int localSweeps_{1}; //!< 单向 SOR 扫描次数，默认为 1，至少为 1。SSOR 与 Cholesky 固定为 1。
        std::size_t blockSize_{32}; //!< 自动分块的行数，范围为 1 至 128，默认 32。
        std::vector<std::size_t> blockOffsets_; //!< 可选连续分界，非空时 blockSize_ 须为 32。
        std::size_t maxDeviceBytes_{
            536870912}; //!< 候选资源预算，单位为字节，默认 512 MiB，须为正。旧状态及未计量的库临时资源另计。
    };

    /**
     * @struct emberfield::AmgPreOptions
     * @brief 保存 AMG 的粗化策略、循环类型和细层平滑开关。
     *
     * @details 层号从零开始，maxLevels_ 包含输入矩阵所在的首层。粗层尺寸是停止粗化的目标，
     * 实际末层也可能因空强图或无有效收缩而大于该值。前后平滑开关只控制相应阶段是否启用，
     * 扫描次数和权重由该阶段的平滑器配置提供。
     *
     * @tparam T 保存强连接阈值的实数类型，支持 float 和 double。
     * @see emberfield::Amg
     */
    template <linalg::Scalar T>
    struct AmgPreOptions {
        int maxLevels_{20}; //!< 层数上限，取 1 至 20，包含首层。
        int coarseRows_{64}; //!< 停止粗化的目标阶数，取 1 至 64。
        int matchingRounds_{8}; //!< 每个匹配阶段的同步轮数，取 1 至 8。
        bool preSmooth_{true}; //!< 是否启用细层前平滑。
        bool postSmooth_{true}; //!< 是否启用细层后平滑。
        T strengthThreshold_{T(0.25)}; //!< 相对于行内最大非对角绝对值的有限阈值，取 [0, 1]。
        bool absorbSingletons_{true}; //!< 两轮单点吸收。
        bool compactSortKeys_{false}; //!< 使用紧凑坐标键。
        AmgCycle cycle_{AmgCycle::V}; //!< 循环类型。
    };

    template <linalg::Scalar T>
    using BlockRelaxationOptions = BlockRelaxationPreOptions<T>; //!< 兼容原有局部预条件调用。

    template <linalg::Scalar T>
    using AmgOptions = AmgPreOptions<T>; //!< 兼容原有 AMG 配置名。
} // namespace emberfield
