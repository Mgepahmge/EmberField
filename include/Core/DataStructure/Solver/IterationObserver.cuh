/**
 * @file include/Core/DataStructure/Solver/IterationObserver.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 表示迭代残差事件并定义观察者接口。
 *
 * @details 回调接收步数、数值残差及其来源，便于上层呈现进度。快照按调用有效，观察者所有权与求解状态独立。
 */
#pragma once
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <optional>
/**
 * @brief EmberField终端观察与进度接口，不持有数值资源。 */
namespace emberfield {
    /**
     * @enum IterationKind
     * @brief 遥测位置，Final不代表又完成一次迭代。
     */
    enum class IterationKind {
        Initial, //!< 初始残差评估。
        Iteration, //!< 算法报告一个迭代位置。
        Final //!< 最终真实残差及终止报告。
    };
    /**
     * @enum ResidualKind
     * @brief 已有残差的计算来源。
     */
    enum class ResidualKind {
        Recursive, //!< 由迭代公式更新得到的残差。
        True //!< 根据当前解直接重算的残差。
    };
    /**
     * @struct emberfield::IterationInfo
     * @brief 单次回调标量快照。
     * @code
     * IterationInfo<double> info;
     * @endcode
     */
    template <linalg::Scalar T>
    struct IterationInfo {
        int iteration_{}; //!< 已有求解器报告的迭代编号。
        T residualNorm_{}; //!< 当前已有残差范数。
        T tolerance_{}; //!< 本次apply的真实停止阈值。
        IterationKind kind_{IterationKind::Initial}; //!< 回调位置。
        ResidualKind residualKind_{ResidualKind::True}; //!< 残差来源。
        std::optional<SolveStatus> status_; //!< 仅Final携带终止状态。
    };
    /**
     * @class emberfield::IterationObserver
     * @brief 同步借用的无异常观察者，不得重入或改动求解器。
     * @tparam T 与求解器一致的实数标量类型。
     * @par 使用示例
     * @code{.cpp}
     * // solver 已成功 setup。订阅的作用域在 observer 和 solver 的生命周期内。
     * struct ResidualObserver : emberfield::IterationObserver<double> {
     *     double lastResidual{};
     *     void onIteration(const emberfield::IterationInfo<double>& info) noexcept override {
     *         lastResidual = info.residualNorm_;
     *     }
     * } observer;
     * {
     *     emberfield::IterationSubscription<double> subscription(solver, &observer);
     *     const auto result = solver.apply(rhs, x);
     *     // 此处可读取 observer.lastResidual 和 result.status_。
     * }
     * @endcode
     */
    template <linalg::Scalar T>
    class IterationObserver {
    public:
        virtual ~IterationObserver() = default; //!< 多态释放，无参数无前提无返回。
        /*!
         * @brief 接收已有标量。
         * @param[in] info 临时快照。
         * @pre 不抛异常，不保留引用，不访问求解器。
         * @note 无返回值。
         * @code
         * observer.onIteration(info);
         * @endcode
         */
        virtual void onIteration(const IterationInfo<T>& info) noexcept { (void)info; }
    };
} // namespace emberfield
