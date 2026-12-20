/**
 * @file include/Backend/Solver/Shared/IterationSubscription.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 按作用域安装并恢复求解器的迭代观察者。
 *
 * @details 订阅守卫借用求解器及观察者。嵌套使用时，内层结束后恢复外层回调，外层结束后恢复进入前的指针。
 */
#pragma once
#include <Backend/Solver/Iterative/Solver.cuh>

namespace emberfield {
    /**
     * @class emberfield::IterationSubscription
     * @brief 在指定作用域内替换求解器的观察者。
     *
     * @details 构造时安装新指针，并保存替换前的指针。析构时恢复原来的注册状态，
     * 因此正常返回和异常展开都能恢复订阅。传入 nullptr 可在作用域内暂停观察。
     * 多个守卫可按后进先出的顺序嵌套，同一作用域内的多次求解共用当前订阅。
     *
     * @par 借用与使用顺序
     * 求解器须覆盖守卫的生命周期。观察者由调用方持有，新观察者须在注册期间有效，
     * 此前的观察者须在恢复后仍可使用。安装、恢复和求解应在同一实例上串行执行。
     * 守卫独占恢复责任，复制与移动均不可用。
     *
     * @tparam T 事件及向量使用的实数精度。
     * @tparam I 求解器的 CSR 索引类型。
     *
     * @par 使用示例
     * 求解器已经准备，rhs 和 x 与矩阵匹配，x 保存初值。输出用于读取本次收到的最后一条事件。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/IterationSubscription.cuh>
     *
     * emberfield::SolveResult<double> observeSolve(emberfield::Solver<double>& solver,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, double& lastResidual) {
     *     struct Recorder : emberfield::IterationObserver<double> {
     *         double value{};
     *
     *         void onIteration(const emberfield::IterationInfo<double>& info) noexcept override {
     *             value = info.residualNorm_;
     *         }
     *     };
     *     Recorder observer;
     *     emberfield::SolveResult<double> report;
     *     {
     *         const emberfield::IterationSubscription<double> subscription(solver, &observer);
     *         report = solver.apply(rhs, x);
     *     }
     *     lastResidual = observer.value;
     *     return report;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IterationSubscription {
    public:
        /*!
         * @brief 安装新观察者并记录原指针。
         * @param[in,out] solver 被借用的求解器。
         * @param[in,out] observer 作用域内借用的观察者，nullptr 表示暂停通知。
         * @pre 求解器空闲，求解器与相关观察者的寿命满足守卫的借用契约。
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
