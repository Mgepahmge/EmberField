/**
 * @file include/Backend/Solver/Iterative/Solver.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义迭代求解器及观察者订阅的统一接口。
 *
 * @details 共同接口将系数准备、借用的向量输入输出和终止报告交给调用方。Cg 与 BiCgStab
 * 根据矩阵性质选用，具体实现负责数学契约和工作区。
 *
 * 观察者借用关系由调用方控制。作用域订阅允许为一次或多次求解临时安装回调并在退出后恢复旧观察者。
 */
#pragma once
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
namespace emberfield {
    /**
     * @class emberfield::Solver
     * @brief 定义迭代线性求解器共用的矩阵准备、求解和终止报告接口。
     *
     * @details Solver 是 Backend 迭代线性求解器的多态入口。
     * 基类定义矩阵准备、求解结果和观察回调的共同接口，具体实现负责各自的
     * 迭代公式、预条件动作以及矩阵与工作区的组织。调用方可以经由同一接口
     * 使用不同算法，并用相同的结果类型决定是否接受求解输出。
     *
     * @par 公共契约与实现选择
     * setup 接收非空、有限值的 CSR 方阵。apply 接收右端项和调用方指定的初值，
     * 向量长度须等于矩阵行数，设备须与已准备的矩阵匹配。调用方应提前同步
     * 对向量的外部访问，并保证同一实例上的 setup、apply 和观察者替换串行执行。
     *
     * Cg 要求矩阵对称正定，所用预条件动作也须固定、线性且对称正定。
     * BiCgStab 可用于非对称系统，若采用预条件，要求该动作在同一次求解中固定且线性。
     * 调用方根据模型或矩阵性质选择实现，并检查具体实现的预条件和存储约束。
     * 切换求解算法后，需要为新的求解器实例准备矩阵。
     *
     * @par 状态转换与资源复用
     * 1. 先按所选算法构造具体实例，设置容差、迭代上限等选项。
     * 2. 调用 setup，使实例进入就绪状态。Cg 和 BiCgStab 在此阶段创建
     *    独立的矩阵快照，准备预条件状态及后续要复用的执行资源和工作向量。
     *    setup 成功后，调用方可释放传入的原矩阵。
     * 3. 调用 apply，从 x 中本次提供的初值开始求解。正常返回时把当前解写回 x，
     *    右端项和输出向量仍由调用方管理。后续右端项可在同一实例上继续求解。
     *    原矩阵的数值或稀疏结构变化后，应再次调用 setup 使新矩阵参与求解。
     *
     * 执行资源随具体求解器实例释放。基类的虚析构函数允许调用方通过
     * std::unique_ptr<Solver<T, I>> 持有和销毁派生实例。
     *
     * @par 终止报告与恢复
     * Cg 和 BiCgStab 在正常退出时报告最终真实残差、迭代次数和终止状态。
     * Converged 表示结果满足配置的残差阈值。达到迭代上限时可根据报告评估
     * 当前近似解。遇到递推条件失效或非有限数值时，应检查系数矩阵、数据和预条件，
     * 并在决定是否重试前检查终止状态。
     *
     * 调用顺序、尺寸或设备错误通过异常报告。Cg 和 BiCgStab 开始 setup 时清除旧的
     * 就绪状态，所以 setup 失败后须重新成功准备矩阵，才能继续调用 apply。
     *
     * @par 观察者与借用周期
     * setObserver 安装可选的迭代观察者并返回之前的借用指针。
     * 回调同步接收求解过程已有的标量信息，观察者须在订阅期间有效。
     * 回调应在返回前复制需要保留的标量，且须遵守无异常、禁止重入的约束。
     * 作用域内的临时订阅可使用 IterationSubscription，在退出作用域时恢复原观察者。
     *
     * @tparam T 向量和矩阵元素使用的实数标量类型。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型。
     *
     * @par 使用示例
     * 已有非空、有限值的 CSR 方阵、右端项和初始解向量，尺寸和设备相匹配。
     * 矩阵性质由调用方根据问题已知条件给出。已知对称正定时可选 CG，
     * 需要处理非对称系统时可选 BiCGStab。示例为两者使用恒等预条件。
     *
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/BiCgStab.cuh>
     * #include <Backend/Solver/Iterative/Cg.cuh>
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     * #include <iostream>
     * #include <memory>
     *
     * emberfield::SolveResult<double> solveSystem(const emberfield::CsrMatrix<double>& matrix,
     *                                             const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x,
     *                                             bool isSymmetricPositiveDefinite) {
     *     std::unique_ptr<emberfield::Solver<double>> solver;
     *     if (isSymmetricPositiveDefinite) {
     *         solver = std::make_unique<emberfield::Cg<double>>();
     *     }
     *     else {
     *         solver = std::make_unique<emberfield::BiCgStab<double>>(emberfield::BiCgStabSolverOptions<double>{},
     *                                                                 std::make_unique<emberfield::Identity<double>>());
     *     }
     *
     *     solver->setup(matrix);
     *     const auto result = solver->apply(rhs, x);
     *     if (result.status_ != emberfield::SolveStatus::Converged) {
     *         std::clog << "Final residual: " << result.residualNorm_ << '\n';
     *     }
     *     return result;
     * }
     * @endcode
     *
     * solver 在函数返回时释放其持有的求解资源，x 与结果报告由调用方继续使用。
     * 调用方应在将 x 用作收敛解之前检查返回状态，接口异常由调用方处理。
     *
     * @see emberfield::Cg
     * @see emberfield::BiCgStab
     * @see emberfield::SolveResult
     * @see emberfield::IterationSubscription
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Solver {
    public:
        Solver() = default; //!< 构造无观察者接口，无参数无前提无返回。
        Solver(const Solver&) noexcept {} //!< 复制不传播借用观察者。
        Solver(Solver&&) noexcept {} //!< 移动不传播借用观察者。
        Solver& operator=(const Solver&) noexcept { return *this; } //!< 赋值保留本实例观察者。
        Solver& operator=(Solver&&) noexcept { return *this; } //!< 移动赋值保留本实例观察者。
        /*!
         * @brief 替换借用观察者。
         * @param[in] observer 可空，存活覆盖订阅期间。
         * @pre 串行调用且不在apply中替换。
         * @return 原观察者。
         * @code{.cpp}
         * auto* old = solver.setObserver(&observer);
         * @endcode
         */
        IterationObserver<T>* setObserver(IterationObserver<T>* observer) noexcept {
            auto* previous = observer_;
            observer_ = observer;
            return previous;
        }
        /*!
         * @brief 多态释放资源，无参数、无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * solver.reset();
         * @endcode
         */
        virtual ~Solver() = default;
        /*!
         * @brief 建立矩阵及预条件状态。
         *
         * @details
         * 准备由具体求解器及预条件动作依赖的矩阵状态。调用时需要同时满足选定算法与预条件子的数学契约，通用方阵检查无法覆盖全部假设。
         *
         * 成功后可以针对同一矩阵重复调用 apply。更换系数时重新准备；准备失败后须按具体实现的状态契约处理。
         *
         * @note 具体实现说明支持的矩阵类别、设备资源和准备失败语义。
         *
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵。
         * @code{.cpp}
         * solver.setup(matrix);
         * @endcode
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 从初值求解 A*x=rhs。
         *
         * @details
         * 借用右端与含初始近似解的向量，求解最近一次成功准备的系统。具体实现使用已绑定的资源执行迭代，并通过状态、迭代计数、残差和容限返回本次终止信息。
         *
         * 调用者按报告状态判断更新后的解能否使用。输入输出存储及同步契约见具体实现，同一实例上的资源准备、观察器替换与迭代执行须串行。
         *
         * @return 含求解终止状态、迭代计数和残差度量的报告。
         *
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出解。
         * @pre setup 成功，尺寸设备匹配。
         * @code{.cpp}
         * auto report = solver.apply(rhs, x);
         * @endcode
         */
        virtual SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) = 0;

    protected:
        /*!
         * @brief 转发已有标量。
         * @param[in] info 当前快照。
         * @pre 串行、观察者有效。
         * @note 无返回，无额外计算。
         * @code{.cpp}
         * notifyIteration(info);
         * @endcode
         */
        void notifyIteration(const IterationInfo<T>& info) noexcept {
            if (observer_) {
                observer_->onIteration(info);
            }
        }

    private:
        IterationObserver<T>* observer_{}; //!< 借用、不随实例复制或移动传播。
    };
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
