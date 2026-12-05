/**
 * @file include/Backend/Solver/Smoother/BiCgStab.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供有限预算的 BiCGStab 平滑器及其配置。
 *
 * @details BiCgStabSmoother 复用 Backend 的 Krylov 工作区和 Core 的 BiCGStab 算法，从调用方传入的近似解出发更新。
 */
#pragma once
#include <Backend/Solver/Shared/KrylovSmoothing.cuh>

namespace emberfield {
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
     * @brief 用有限预算的 BiCGStab 更新当前近似解。
     *
     *  @details 可用于非对称方阵。递推依赖影子残差、步长与稳定化系数，遇到退化的分母或稳定化系数会报告中断。
     *  平滑路径使用恒等预条件动作，以真实残差二范数和绝对容差判定提前结束。
     *  真实残差刷新后若继续迭代，则从刷新后的残差重启递推。
     *
     *  @par 准备与复用
     *  setup() 在矩阵设备构造独立的规范 CSR 快照、乘法计划及算法所需向量。
     *  成功后可释放原矩阵。同一矩阵的后续调用复用资源，系数或结构变化后须重新准备。
     *  候选准备失败时保留最近成功状态，实例应串行使用。
     *
     *  @par 初值、退出和异常
     *  apply() 先复制 rhs 和已有 x 到独立缓存，允许两者引用同一向量。
     *  Core 返回收敛或预算耗尽时写回当前近似解。递推中断或非有限状态转为 std::runtime_error，
     *  异常发生在写回前，内部缓存可能已经更新。尚未准备时抛 std::logic_error，尺寸或设备不匹配时抛
     * std::invalid_argument。 构造时要求非负预算、有限非负容差及正的刷新周期，违反约束抛 std::invalid_argument。
     *
     *  @tparam T 系数及向量的实数精度，支持 float 和 double。
     *  @tparam I CSR 索引类型。
     *
     *  @par 使用示例
     * 调用方已提供有效矩阵、同设备的右端及初始化过的近似解。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/BiCgStab.cuh>
     *
     * void smoothWithBiCgStab(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     const emberfield::BiCgStabSmrOptions<double> options{3, 1e-10, 20};
     *     emberfield::BiCgStabSmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     // 后续阶段可从更新后的 x 继续。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    using BiCgStabSmoother = iteration::KrylovSmoothing<T, I, BiCgStabSmrOptions<T>, BiCgStabSolverOptions<T>>;
} // namespace emberfield
