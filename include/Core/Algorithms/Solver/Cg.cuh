/**
 * @file include/Core/Algorithms/Solver/Cg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 对借用的线性代数资源执行预条件 CG。
 *
 * @details
 * 算法显式更新残差、预条件残差、方向及矩阵乘积，并在候选收敛及配置周期校核真实残差。退出时填写一致的最终报告，迭代向量由调用者持有。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Solver/Options.cuh>
#include <algorithm>
#include <cmath>
/**
 * @brief 不拥有执行资源的领域算法。 */
namespace emberfield::algorithms {
    /**
     * @struct emberfield::algorithms::CgWorkspace
     * @brief 将 CG 的右端项、原地解和四个临时向量作为一个整体借给算法。
     *
     * @details Backend 创建并持有向量。CgWorkspace 只保存引用，
     * 可按值传给 cg。调用方负责保证所有向量在求解完成前有效。
     *
     * @par 数据布局与别名
     * 每个向量都是长度等于系数矩阵行数的设备全局存储向量，
     * 位于运算接口绑定矩阵的同一设备。各向量的存储互不重叠。
     * 例如 r 与 product 必须独立，因为残差更新要同时读取旧残差和矩阵乘积。
     * Backend 的 Cg::apply 允许外部右端项与解别名，是因为它们先进入两个独立的
     * 内部向量，传到这一层时已满足互不重叠的约束。
     *
     * @par 读写顺序
     * rhs 在调用期间只读。x 进入算法时必须装有初值，退出时保存当前近似解。
     * 算法先把真实残差写入 r，应用预条件得到 z，再以 z 构造或更新 p。
     * product 保存 A*p，供步长计算和递推残差更新使用。
     * 每次调用都会根据本次输入初始化需要的中间量，同一组缓冲区可顺序服务多次求解。
     *
     * @par 退出后的状态
     * 正常退出前，算法会把重新计算的真实残差写入 r。
     * z、p 和 product 是过程数据，在初值收敛等提前退出的路径上可能尚未写入。
     * 若运算接口或预条件动作抛出异常，可写向量可能已被部分更新。
     *
     * @tparam T 与运算接口和所有向量一致的实数标量类型。
     *
     * @code
     * // operations 已绑定矩阵，precondition 已准备，observe 为无异常观察回调。
     * // 以下六个设备向量已经分配在同一设备，且各自使用不同的存储。
     * emberfield::algorithms::CgWorkspace<double> work{rhs, x, r, z, p, product};
     * const auto result = emberfield::algorithms::cg(options, operations, precondition, work, observe);
     * @endcode
     *
     * @see emberfield::algorithms::cg
     */
    template <linalg::Scalar T>
    struct CgWorkspace {
        const Vector<T>& rhs_; //!< 借用rhs向量，不拥有存储。
        Vector<T>& x_; //!< 借用x向量，不拥有存储。
        Vector<T>& r_; //!< 借用r向量，不拥有存储。
        Vector<T>& z_; //!< 借用z向量，不拥有存储。
        Vector<T>& p_; //!< 借用p向量，不拥有存储。
        Vector<T>& product_; //!< 借用product向量，不拥有存储。
    };
    /*!
     * @brief 在调用方提供的存储上执行Cg，最终重新验证真实残差。
     *
     * @details 从 x
     * 的初值直接计算真实残差，并以绝对容限和相对容限乘右端二范数的较大者为阈值。初值达标时报告零次迭代。迭代预算为零时仍给出初始及最终真实残差。
     *
     * 每步对残差应用预条件，计算 rho = r·z。首步及重启后以 z 初始化方向，其余步按新旧 rho
     * 的比值更新方向。随后计算矩阵与方向的乘积，以 rho 除以方向曲率得到步长，原地更新解和递推残差。rho
     * 或曲率非正时进入终止复核，非有限标量报告数值失败。
     *
     * 递推残差触发候选收敛或达到刷新周期时，直接重算
     * b−Ax。尚未收敛时从新残差重启方向。所有退出路径最后复算真实残差，并向观察器区分初始、递推、刷新和最终事件。普通一步包含一次矩阵向量乘和一次预条件动作，其余工作随向量长度线性增长。
     *
     * 工作区视图的所有向量由调用方持有。算法原地写解与缓存；算子异常直接传播，此时调用者应丢弃本次部分更新的候选。
     *
     * @param[in,out] s 借用只读右端、包含初值并接收近似解的向量，以及互不重叠的工作向量。
     * @return 终止状态、迭代计数和最终真实残差。右端范数为零时，相对残差字段取绝对残差。
     *
     * @tparam T 实数。
     * @tparam Operations 满足KrylovOperations的借用执行接口。
     * @tparam Precondition 固定线性预条件动作；CG另要求对称正定。
     * @tparam Observer 无异常标量观察回调。
     * @param[in] options 有效容差/迭代/刷新配置。
     * @param[in] operations 已绑定矩阵的执行接口。
     * @param[in,out] precondition 已准备的预条件动作。
     * @param[in] observe 同步观察回调，不保留引用、不重入。
     * @pre 同设备global、形状匹配，无交叠，资源覆盖调用；数学前提由调用方保证。
     * @code
     * auto report = cg(options,operations,precondition,work,observe);
     * @endcode
     */
    template <linalg::Scalar T, class Operations, class Precondition, class Observer>
        requires KrylovOperations<Operations, T> && PreconditionAction<Precondition, T> && IterationSink<Observer, T>
    SolveResult<T> cg(const PcgSolverOptions<T>& options, Operations& operations, Precondition& precondition,
                      CgWorkspace<T> s, Observer& observe) {
        const auto finish = [&](SolveStatus status, int iterations, T normB, T tolerance) -> SolveResult<T> {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::finish", emberfield::NvtxColor::Magenta);

            operations.residual(s.rhs_, s.x_, s.r_);
            const T residual = operations.norm(s.r_);
            if (!std::isfinite(residual) || !std::isfinite(normB)) {
                status = SolveStatus::NonFinite;
            }
            else if (residual <= tolerance) {
                status = SolveStatus::Converged;
            }
            else if (status == SolveStatus::Converged) {
                status = SolveStatus::MaxIterations;
            }
            observe({iterations, residual, tolerance, IterationKind::Final, ResidualKind::True, status});
            return {status, iterations, residual, normB > 0 ? residual / normB : residual};
        };

        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::solve", emberfield::NvtxColor::Magenta);


        const T normB = operations.norm(s.rhs_);
        const T tolerance = std::max(options.absoluteTolerance_, options.relativeTolerance_ * normB);
        operations.residual(s.rhs_, s.x_, s.r_);
        T residual = operations.norm(s.r_);
        observe({0, residual, tolerance, IterationKind::Initial, ResidualKind::True, {}});
        if (!std::isfinite(normB) || !std::isfinite(residual)) {
            return finish(SolveStatus::NonFinite, 0, normB, tolerance);
        }
        if (residual <= tolerance) {
            return finish(SolveStatus::Converged, 0, normB, tolerance);
        }
        T previousRho = 0;
        bool fresh = true;
        for (int k = 0; k < options.maxIterations_; ++k) {
            EMBERFIELD_NVTX_SCOPE("emberfield::Cg::iteration");
            const int iterations = k + 1;
            precondition.apply(s.r_, s.z_);
            const T rho = operations.dot(s.r_, s.z_);
            if (!std::isfinite(rho)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (rho <= 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            if (fresh) {
                operations.copy(s.z_, s.p_);
                fresh = false;
            }
            else {
                const T beta = rho / previousRho;
                if (!std::isfinite(beta)) {
                    return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
                }
                operations.scale(beta, s.p_);
                operations.axpy(T(1), s.z_, s.p_);
            }
            operations.multiply(s.p_, s.product_);
            const T curvature = operations.dot(s.p_, s.product_);
            if (!std::isfinite(curvature)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            if (curvature <= 0) {
                return finish(SolveStatus::Breakdown, iterations, normB, tolerance);
            }
            const T alpha = rho / curvature;
            if (!std::isfinite(alpha)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            operations.axpy(alpha, s.p_, s.x_);
            operations.axpy(-alpha, s.product_, s.r_);
            residual = operations.norm(s.r_);
            if (!std::isfinite(residual)) {
                return finish(SolveStatus::NonFinite, iterations, normB, tolerance);
            }
            const bool refreshed = residual <= tolerance || iterations % options.residualRefreshInterval_ == 0;
            if (refreshed) {
                EMBERFIELD_NVTX_SCOPE("emberfield::Cg::residualRefresh");
                operations.residual(s.rhs_, s.x_, s.r_);
                residual = operations.norm(s.r_);
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
                if (!std::isfinite(residual) || residual <= tolerance) {
                    return finish(SolveStatus::MaxIterations, iterations, normB, tolerance);
                }
                fresh = true;
            }
            if (!refreshed) {
                observe({iterations, residual, tolerance, IterationKind::Iteration, ResidualKind::Recursive, {}});
            }
            previousRho = rho;
        }
        return finish(SolveStatus::MaxIterations, options.maxIterations_, normB, tolerance);
    }
} // namespace emberfield::algorithms
