/**
 * @file include/Backend/Solver/Shared/IterationSubscription.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理作用域内的迭代观察者订阅。
 */
#pragma once
#include <Backend/Solver/Iterative/Solver.cuh>

namespace emberfield {
    /**
     * @class emberfield::IterationSubscription
     * @brief 成对替换及恢复观察者，求解器必须比订阅存活更久。
     * @code{.cpp}
     * IterationSubscription<double> subscription(solver, &observer);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IterationSubscription {
    public:
        /*!
         * @brief 订阅。
         * @param[in] solver 借用实例。
         * @param[in,out] observer 可空观察者。
         * @pre 串行且双方生命周期覆盖本对象。
         * @note 无返回。
         * @code{.cpp}
         * IterationSubscription<double> s(solver, &observer);
         * @endcode
         */
        IterationSubscription(Solver<T, I>& solver, IterationObserver<T>* observer) noexcept :
            solver_(solver), previous_(solver.setObserver(observer)) {}
        ~IterationSubscription() { solver_.setObserver(previous_); } //!< 恢复旧观察者。
        IterationSubscription(const IterationSubscription&) = delete; //!< 禁止复制。
        IterationSubscription& operator=(const IterationSubscription&) = delete; //!< 禁止赋值。
    private:
        Solver<T, I>& solver_; //!< 借用求解器。
        IterationObserver<T>* previous_; //!< 被替换的借用指针。
    };
} // namespace emberfield
