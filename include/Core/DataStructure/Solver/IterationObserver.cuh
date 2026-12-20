/**
 * @file include/Core/DataStructure/Solver/IterationObserver.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义同步迭代事件与观察者接口。
 *
 * @details 事件传递算法已计算的标量，包括残差估计、停止阈值和终态。
 * Backend 借用观察者，供调用方记录进度、收集历史或消费最终报告。
 */
#pragma once
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <optional>

namespace emberfield {
    /**
     * @enum IterationKind
     * @brief 标识报告在一次求解中的位置。
     *
     * @details 初始和最终事件可具有相同轮号，例如初始解已满足停止阈值。
     * 递推提前中断时，最终事件也可能是某一轮首次发出的事件。
     */
    enum class IterationKind {
        Initial, //!< 在初始近似解上计算真实残差，轮号为零。
        Iteration, //!< 算法报告一处迭代进展，残差来源见 ResidualKind。
        Final //!< 使用退出时的真实残差报告终止状态。
    };
    /**
     * @enum ResidualKind
     * @brief 区分递推残差和直接重算的真实残差。
     *
     * @details CG 和 BiCGStab 的普通迭代可报告递推残差，周期性刷新与收敛复核使用真实残差。
     * Richardson 每轮直接重算残差。当前求解算法的初始事件与最终事件均使用真实残差。
     */
    enum class ResidualKind {
        Recursive, //!< 迭代公式递推得到的残差。
        True //!< 使用当前解和系数矩阵直接计算的 b - A*x。
    };

    /**
     * @struct emberfield::IterationInfo
     * @brief 表示一次观察回调携带的标量快照。
     *
     * @details kind_ 标识初始、迭代或最终位置。residualKind_ 标识该范数的来源，
     * 共享的 tolerance_ 是当前求解用于确认收敛的绝对阈值。判断终止原因时读取最终事件的 status_。
     *
     * @tparam T 与被观察求解一致的实数类型，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct IterationInfo {
        int iteration_{}; //!< 算法报告的轮号，初始事件为零。
        T residualNorm_{}; //!< 按 residualKind_ 指定来源计算的残差二范数。
        T tolerance_{}; //!< 当前求解的停止阈值，与残差范数同量纲。
        IterationKind kind_{IterationKind::Initial}; //!< 报告位置，默认 Initial。
        ResidualKind residualKind_{ResidualKind::True}; //!< 范数来源，默认 True。
        std::optional<SolveStatus> status_; //!< 最终事件中的数值终止原因，其余事件为空。
    };

    /**
     * @class emberfield::IterationObserver
     * @brief 接收同一求解调用中的同步残差事件。
     *
     * @details 具体观察者可通过覆写 onIteration() 累计迭代统计、更新显示或保存终态，
     * 基类提供空回调。求解器仅传递已计算的标量。CG 与 BiCGStab 的迭代事件可能来自递推数组，
     * 更新进度时可通过 residualKind_ 识别来源。最终事件与返回的 SolveResult 对应，
     * 包含终止状态和当前近似解的真实残差。
     *
     * @par 借用与回调约束
     * 通过 Solver::setObserver 安装借用指针，或用 IterationSubscription 在退出作用域时恢复原订阅。
     * 观察者在订阅期间保持有效。回调发生在求解调用内，返回前可复制需要保留的字段。
     * 回调应遵守 noexcept，避免重入求解器或修改该次求解关联的矩阵、向量和执行资源。
     *
     * @par 事件顺序
     * 正常返回时先报告初始事件，再报告零个或多个迭代事件，最后发送带状态的最终事件。
     * 初值达标时，初始与最终事件均可具有轮号零。底层操作抛出异常时，求解调用可能在最终通知前退出。
     *
     * @tparam T 与所观察求解一致的实数类型，支持 float 和 double。
     *
     * @par 使用示例
     * 示例接收已完成 setup 的求解器。临时订阅覆盖 apply 调用，并先于观察者销毁。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/IterationSubscription.cuh>
     *
     * std::optional<double> observeFinalResidual(emberfield::Solver<double>& solver,
     *                                            const emberfield::Vector<double>& rhs,
     *                                            emberfield::Vector<double>& x) {
     *     struct FinalObserver : emberfield::IterationObserver<double> {
     *         std::optional<double> lastResidual;
     *
     *         void onIteration(const emberfield::IterationInfo<double>& info) noexcept override {
     *             if (info.kind_ == emberfield::IterationKind::Final) {
     *                 lastResidual = info.residualNorm_;
     *             }
     *         }
     *     };
     *
     *     FinalObserver observer;
     *     {
     *         const emberfield::IterationSubscription<double> subscription(solver, &observer);
     *         solver.apply(rhs, x);
     *     }
     *     return observer.lastResidual;
     * }
     * @endcode
     */
    template <linalg::Scalar T>
    class IterationObserver {
    public:
        virtual ~IterationObserver() = default; //!< 通过基类指针析构具体观察者。

        /*!
         * @brief 在求解调用内处理一次标量快照。
         *
         * @details 基类默认忽略事件。覆写时可保存所需字段的值，或使用快照更新外部统计。
         *
         * @param[in] info 本次调用期间有效的事件快照。
         * @pre 覆写遵守 noexcept，避免重入求解器，并在返回前结束对快照的借用。
         */
        virtual void onIteration(const IterationInfo<T>& info) noexcept { (void)info; }
    };
} // namespace emberfield
