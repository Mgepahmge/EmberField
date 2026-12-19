/**
 * @file include/Backend/Solver/Smoother/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中定义平滑器的参数。
 *
 * @details 各 SmrOptions 仅配置对应平滑器的单次更新动作。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <cstddef>
#include <vector>

namespace emberfield {
    /**
     * @struct emberfield::JacobiSmrOptions
     * @brief 控制单次 Jacobi 平滑调用内部的扫描次数和权重。
     *
     * @details 每轮以此权重缩放逆对角乘残差所得的校正。外层可重复调用同一个已准备组件。
     * @tparam T 权重的实数精度。
     */
    template <linalg::Scalar T>
    struct JacobiSmrOptions {
        int sweeps_{2}; //!< 单次调用的扫描次数，默认 2，至少为 1。
        T weight_{T(2) / T(3)}; //!< 有限权重，取 (0, 2)，默认为 2/3。
    };

    /**
     * @struct emberfield::BlockSorSmrOptions
     * @brief 配置分块 SOR 平滑。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @tparam T 权重参数的实数精度。
     * @see emberfield::BlockSorSmoother
     */
    template <linalg::Scalar T>
    struct BlockSorSmrOptions {
        bool backward_{false}; //!< 为 true 时按降序扫描，默认升序。
        T omega_{1}; //!< 有限松弛权重，取 (0, 2)，默认 1。
        int localSweeps_{1}; //!< 单向扫描次数，至少为 1。
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
        int outerSweeps_{1}; //!< 每次调用的完整残差校正次数，至少为 1。
        T damping_{1}; //!< 各轮校正的缩放，须为有限正数。
    };

    /**
     * @struct emberfield::BlockSsorSmrOptions
     * @brief 配置分块 SSOR 平滑。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @tparam T 权重参数的实数精度。
     * @see emberfield::BlockSsorSmoother
     */
    template <linalg::Scalar T>
    struct BlockSsorSmrOptions {
        T omega_{1}; //!< 有限松弛权重，取 (0, 2)，默认 1。
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
        int outerSweeps_{1}; //!< 每次调用的完整残差校正次数，至少为 1。
        T damping_{1}; //!< 各轮校正的缩放，须为有限正数。
    };

    /**
     * @struct emberfield::BlockCholeskySmrOptions
     * @brief 配置分块 Cholesky 平滑。
     *
     * @details 自动分块允许末块缩短。显式分界必须严格递增，从零覆盖至矩阵阶数。
     * 候选设备预算覆盖局部准备中计量的空间，旧状态和库内部未计量空间另计。
     * @tparam T 权重参数的实数精度。
     * @see emberfield::BlockCholeskySmoother
     */
    template <linalg::Scalar T>
    struct BlockCholeskySmrOptions {
        std::size_t blockSize_{32}; //!< 自动块长，范围为 1 至 128。
        std::vector<std::size_t> blockOffsets_; //!< 可选显式分界，每块 1 至 128 行，使用时 blockSize_ 保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 计量的候选设备字节上限，须为正。
        int outerSweeps_{1}; //!< 每次调用的完整残差校正次数，至少为 1。
        T damping_{1}; //!< 各轮校正的缩放，须为有限正数。
    };

    /**
     * @struct emberfield::CgSmrOptions
     * @brief 配置每次 CG 平滑的预算及真实残差规则。
     *
     * @details 配置在构造时校验。零预算只评估初值，不推进迭代。
     * 相对容差在适配器内固定为零。刷新间隔只控制周期性刷新，候选达标时和退出时也可重算真实残差。
     *
     * @tparam T 绝对残差阈值的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct CgSmrOptions {
        int maxIterations_{2}; //!< 单次调用的迭代预算，默认 2，允许 0。
        T absoluteTolerance_{0}; //!< 有限非负的绝对残差阈值，默认 0。
        int residualRefreshInterval_{50}; //!< 真实残差刷新间隔，默认 50 轮，至少为 1。
    };

    /**
     * @struct emberfield::BiCgStabSmrOptions
     * @brief 配置每次 BiCGStab 平滑的预算及真实残差规则。
     *
     * @details 配置在构造时校验。零预算只评估初值，不推进迭代。
     * 相对容差在适配器内固定为零。刷新间隔只控制周期性刷新，候选达标时和退出时也可重算真实残差。
     *
     * @tparam T 绝对残差阈值的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct BiCgStabSmrOptions {
        int maxIterations_{2}; //!< 单次调用的迭代预算，默认 2，允许 0。
        T absoluteTolerance_{0}; //!< 有限非负的绝对残差阈值，默认 0。
        int residualRefreshInterval_{50}; //!< 真实残差刷新间隔，默认 50 轮，至少为 1。
    };

    /**
     * @struct emberfield::ChebyshevSmrOptions
     * @brief 配置固定次数的 Chebyshev 更新与谱区间。
     *
     * @details 端点描述 D⁻¹A 的目标谱段，D 为 A 的对角部分。用于多重网格时，
     * 可按层指定需衰减的高端谱段。每次 apply() 重启递推并执行 sweeps_ 次更新。
     * 两端均为零时，在 setup() 中由缩放行和确定上端点，再按 spectralLowerFraction_ 选择下端点。
     * 显式配置须同时提供两个有限正端点，且下端点不大于上端点，比例字段仅在自动模式下校验和使用。
     * 两种模式都要求 sweeps_ 至少为 1，实际区间须通过递推系数的表示范围检查。
     *
     * @tparam T 实数精度，支持 float 和 double。
     * @see emberfield::ChebyshevSmoother
     */
    template <linalg::Scalar T>
    struct ChebyshevSmrOptions {
        T lowerEigenvalue_{0}; //!< 正谱下端点。与上端点同时为零时自动选段。
        T upperEigenvalue_{0}; //!< 有限且不小于下端点的谱上端点。与下端点同时为零时自动选段。
        int sweeps_{2}; //!< 一次应用的固定更新次数，至少为 1，默认 2。
        T spectralLowerFraction_{T(0.1)}; //!< 自动选段时下端点与上端点的比例，取 (0, 1)，显式区间忽略。
    };
} // namespace emberfield
