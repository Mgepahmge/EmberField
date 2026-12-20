/**
 * @file include/Backend/Solver/Preconditioner/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中定义预条件子的参数。
 *
 * @details 各 PreOptions 配置预条件主体。前后平滑器通过独立工厂配置。
 */
#pragma once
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
     * @struct emberfield::BlockSorPreOptions
     * @brief 配置分块 SOR 预条件校正。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @tparam T 权重参数的实数精度。
     * @see emberfield::BlockSor
     */
    template <linalg::Scalar T>
    struct BlockSorPreOptions {
        bool backward_{false}; //!< 为 true 时按降序扫描，默认升序。
        T omega_{1}; //!< 有限松弛权重，取 (0, 2)，默认 1。
        int localSweeps_{1}; //!< 单向扫描次数，至少为 1。
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
    };

    /**
     * @struct emberfield::BlockSsorPreOptions
     * @brief 配置分块 SSOR 预条件校正。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @tparam T 权重参数的实数精度。
     * @see emberfield::BlockSsor
     */
    template <linalg::Scalar T>
    struct BlockSsorPreOptions {
        T omega_{1}; //!< 有限松弛权重，取 (0, 2)，默认 1。
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
    };

    /**
     * @struct emberfield::BlockCholeskyPreOptions
     * @brief 配置分块 Cholesky 预条件校正。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @see emberfield::BlockCholesky
     */
    struct BlockCholeskyPreOptions {
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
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

    /**
     * @struct emberfield::ChebyshevPreOptions
     * @brief 配置固定次数的 Chebyshev 更新与谱区间。
     *
     * @details 区间针对主体动作所用的 D⁻¹A。主体以零初值执行 sweeps_ 次固定更新，
     * 该次数独立于前后平滑工厂的调用次数。两端均为零时，主体在 setup() 中自动选段，
     * spectralLowerFraction_ 决定下端点占上端点的比例。显式配置要求两个端点均有限且为正，
     * 下端点不大于上端点，系数可表示。显式区间下，比例字段不参与主体校正。
     *
     * @tparam T 实数精度，支持 float 和 double。
     * @see emberfield::ChebyshevPreconditioner
     */
    template <linalg::Scalar T>
    struct ChebyshevPreOptions {
        T lowerEigenvalue_{0}; //!< 正谱下端点。与上端点同时为零时自动选段。
        T upperEigenvalue_{0}; //!< 有限且不小于下端点的谱上端点。与下端点同时为零时自动选段。
        int sweeps_{2}; //!< 一次应用的固定更新次数，至少为 1，默认 2。
        T spectralLowerFraction_{T(0.1)}; //!< 自动选段时下端点与上端点的比例，取 (0, 1)，显式区间忽略。
    };

    /**
     * @struct emberfield::FsaiPreOptions
     * @brief 配置 FSAI 因子的每行存储上限和主体准备预算。
     *
     * @details 行宽包含对角。取 1 时主体只进行正对角逆缩放。增大上限允许保留更多
     * 一跳下三角邻居，也可能增加局部分解和两次 SpMV 的工作量。实际行宽还取决于
     * 输入行中可选的非零邻居。
     *
     * maxDeviceBytes_ 默认 512 MiB，以字节限制一次候选准备累计计量的显式分配。
     * 计量包括输入快照估计、因子及转置、显式构造和 SpMV 暂存，以及预先保留的向量容量。
     * 候选与旧状态并存、规范化内部临时区、库隐藏分配和可选平滑资源可产生额外显存开销。
     * 前后平滑另由 Fsai 构造时传入的工厂及次数决定。
     *
     * @tparam T 与预条件子匹配的实数精度，支持 float 和 double。
     * @see emberfield::Fsai
     * @see emberfield::PreconditionerSmootherFactories
     */
    template <linalg::Scalar T>
    struct FsaiPreOptions {
        int maxRowEntries_{16}; //!< 含对角的每行存储上限，取 1 至 16，默认 16。
        std::size_t maxDeviceBytes_{536870912}; //!< 候选主体的累计计量预算，单位为字节，须为正。
    };
} // namespace emberfield
