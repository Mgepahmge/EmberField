/**
 * @file include/Backend/Solver/Iterative/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中定义迭代求解器的参数。
 *
 * @details 各 SolverOptions 配置外层预算、停止阈值及算法专用参数。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>

namespace emberfield {
    /**
     * @struct emberfield::PcgSolverOptions
     * @brief 配置预条件共轭梯度的迭代预算、停止阈值与残差刷新。
     *
     * @details 对右端 b，停止阈值取绝对容差与相对容差乘以右端二范数两者中的较大值。
     * 当 b 为零时使用绝对容差。PCG 在递推残差达到阈值或到达刷新周期时计算 b - A*x，
     * 使用真实残差确认是否停止。刷新后继续迭代时，从刷新后的残差重新建立搜索方向。
     *
     * @tparam T 矩阵与向量的实数类型，支持 float 和 double。
     * @see emberfield::algorithms::cg
     */
    template <linalg::Scalar T>
    struct PcgSolverOptions {
        int maxIterations_{1000}; //!< 非负，默认 1000。为零时只评估初值。
        T relativeTolerance_{
            std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 有限且在 [0, 1) 内，默认 float 为 1e-5，double 为 1e-8。
        T absoluteTolerance_{0}; //!< 与残差二范数同量纲的非负有限值，默认 0。
        int residualRefreshInterval_{50}; //!< 正整数，默认每 50 轮刷新一次真实残差。
    };

    /**
     * @struct emberfield::BiCgStabSolverOptions
     * @brief 配置右预条件 BiCGStab 的预算、停止阈值与递推刷新。
     *
     * @details 阈值与 PcgSolverOptions 相同。BiCGStab 在周期刷新或递推残差提示收敛时
     * 用 b - A*x 复核，其中包括同一轮第一段解更新后可能提前达标的情况。若复核后继续迭代，
     * 从真实残差重建影子残差并重启递推。
     *
     * @tparam T 矩阵与向量的实数类型，支持 float 和 double。
     * @see emberfield::algorithms::biCgStab
     */
    template <linalg::Scalar T>
    struct BiCgStabSolverOptions {
        int maxIterations_{1000}; //!< 非负，默认 1000。为零时只评估初值。
        T relativeTolerance_{
            std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 有限且在 [0, 1) 内，默认 float 为 1e-5，double 为 1e-8。
        T absoluteTolerance_{0}; //!< 与残差二范数同量纲的非负有限值，默认 0。
        int residualRefreshInterval_{50}; //!< 正整数，默认每 50 轮刷新一次真实残差。
    };

    /**
     * @struct emberfield::GmresSolverOptions
     * @brief 配置重启 GMRES 的迭代预算、基维数和停止阈值。
     *
     * @details 总预算跨所有重启周期累计，重新调用 apply 时重新计数。
     * setup 以 restart_、矩阵阶数和 maxIterations_ 的最小值确定基容量。周期长度越大，
     * 可保留的搜索方向越多，设备基向量和主机小系统的容量也越大。
     *
     * 停止阈值为 max(atol, rtol × ||b||₂)，收敛状态由真实残差确认。
     * 零右端时使用绝对容差。maxIterations_ 为零时只检查初值，仍可能返回收敛。
     * 选项由构造函数复制并校验，预条件子通过构造函数的独立参数提供。
     *
     * @tparam T 向量和容差的实数精度，支持 float 和 double。
     * @see emberfield::Gmres
     */
    template <linalg::Scalar T>
    struct GmresSolverOptions {
        int maxIterations_{1000}; //!< Arnoldi 步数总上限，非负，默认 1000。零表示只检查初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5)
                                                    : T(1e-8)}; //!< 取 [0, 1)，默认 float 为 1e-5，double 为 1e-8。
        T absoluteTolerance_{0}; //!< 有限非负，与残差二范数同量纲，默认 0。
        int restart_{30}; //!< 每周期的 Arnoldi 步数上限，须为正，默认 30。
    };

    /**
     * @struct emberfield::RichardsonSolverOptions
     * @brief 配置预条件 Richardson 的校正预算、停止阈值和外层松弛。
     *
     * @details 阈值与 PcgSolverOptions 相同。每轮先对当前残差 r 应用预条件动作得到校正 z，
     * 再用 x += omega_ * z 更新近似解，随后重算真实残差。omega_ 只缩放这一步外层更新，
     * 平滑器和预条件子的配置由各自接口提供。
     *
     * @tparam T 矩阵与向量的实数类型，支持 float 和 double。
     * @see emberfield::algorithms::richardson
     */
    template <linalg::Scalar T>
    struct RichardsonSolverOptions {
        int maxIterations_{1000}; //!< 非负，默认 1000。为零时只评估初值。
        T relativeTolerance_{
            std::same_as<T, float> ? T(1e-5) : T(1e-8)}; //!< 有限且在 [0, 1) 内，默认 float 为 1e-5，double 为 1e-8。
        T absoluteTolerance_{0}; //!< 与残差二范数同量纲的非负有限值，默认 0。
        T omega_{1}; //!< 外层校正的有限正权重，默认 1。
    };

    /**
     * @struct emberfield::ChebyshevSolverOptions
     * @brief 配置求解预算、容差与谱区间。
     *
     * @details 端点须覆盖实际预条件算子 BA 的正谱，使用恒等预条件时对应 A。
     * 两个端点默认均为零，构造前由调用方填写，并要求有限、为正、下界不大于上界且递推系数可表示。
     * 停止阈值取绝对容差和相对容差乘以右端二范数两者的较大值。
     * maxIterations_ 为零时只评估初值，仍可根据真实残差返回收敛或非有限状态。
     *
     * @tparam T 实数精度，支持 float 和 double。
     * @see emberfield::Chebyshev
     */
    template <linalg::Scalar T>
    struct ChebyshevSolverOptions {
        T lowerEigenvalue_{0}; //!< 正且有限的谱下端点，构造组件前必填。
        T upperEigenvalue_{0}; //!< 有限且不小于下端点的谱上端点，构造组件前必填。
        int maxIterations_{1000}; //!< 非负预算，为零时只评估初值。
        T relativeTolerance_{std::same_as<T, float> ? T(1e-5)
                                                    : T(1e-8)}; //!< 取 [0, 1)，默认 float 为 1e-5，double 为 1e-8。
        T absoluteTolerance_{0}; //!< 有限非负，与残差二范数同量纲，默认 0。
    };
} // namespace emberfield
