/**
 * @file include/Backend/Solver/Iterative/Solver.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义迭代线性求解器的公共接口。
 *
 * @details Solver 统一矩阵准备、初值与结果交换以及迭代事件通知。具体实现负责系数快照、预条件子和可复用工作区。
 */
#pragma once
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>

namespace emberfield {
    /**
     * @class emberfield::Solver
     * @brief 通过统一接口准备一个稀疏系统并求解多组右端。
     *
     * @details 构造具体求解器时配置停止规则，并按需转移预条件子的独占所有权。
     * setup() 准备矩阵派生资源并为同一系数矩阵建立预条件状态。apply() 从调用方给定的初值开始，
     * 在原输出分配中写回终止时的近似解，并返回报告。系数相同的新右端可复用准备结果，
     * 调用方可逐次选择零初值或使用上一解作为热启动。
     *
     * @par 选择实现与检查结果
     * PCG 适用对称正定系统，并要求固定、线性且对称正定的预条件动作。BiCGStab 可处理非对称方阵，
     * 采用右预条件。Richardson 用预条件校正和外层权重更新近似解，其收敛性取决于矩阵与两者的组合。
     * 每次正常返回后读取 SolveResult::status_ 判断收敛，报告还提供退出轮数和最终真实残差。
     * 矩阵准备或执行失败也可通过异常传播。
     *
     * @par 所有权与观察
     * 矩阵准备、求解及注册观察者应在同一实例上串行安排。通过 setObserver() 安装借用指针，
     * 或用 IterationSubscription 在作用域退出时恢复原指针。观察者在注册期间保持有效，
     * 同步回调只在调用期间借用事件，且应避免重入。基类复制或移动构造时从空订阅开始，
     * 赋值保留目标原订阅。
     *
     * @tparam T 系数和向量的实数精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型。
     *
     * @par 使用示例
     * 调用方提供已知性质的矩阵，以及同设备、等长的右端和已初始化的解向量。两条路径均独占恒等预条件子。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/BiCgStab.cuh>
     * #include <Backend/Solver/Iterative/Pcg.cuh>
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     * #include <memory>
     *
     * bool solveSparseSystem(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, bool symmetricPositiveDefinite) {
     *     std::unique_ptr<emberfield::Solver<double>> solver;
     *     if (symmetricPositiveDefinite) {
     *         solver = std::make_unique<emberfield::Pcg<double>>(
     *             emberfield::PcgSolverOptions<double>{}, std::make_unique<emberfield::Identity<double>>());
     *     }
     *     else {
     *         solver = std::make_unique<emberfield::BiCgStab<double>>(
     *             emberfield::BiCgStabSolverOptions<double>{}, std::make_unique<emberfield::Identity<double>>());
     *     }
     *     solver->setup(matrix);
     *     const auto report = solver->apply(rhs, x);
     *     return report.status_ == emberfield::SolveStatus::Converged;
     * }
     * @endcode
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
         * @brief 替换当前借用的迭代观察者。
         *
         * @details 新指针在后续事件中生效。传入 nullptr 解除订阅，可保存返回值供稍后恢复。
         * 观察者对象由外部持有，注册关系覆盖其所有回调。
         *
         * @param[in,out] observer 新观察者，可为空。
         * @pre 求解器空闲，观察者生命期覆盖注册时间。
         * @return 替换前的借用指针，未安装时为空。
         */
        IterationObserver<T>* setObserver(IterationObserver<T>* observer) noexcept {
            auto* previous = observer_;
            observer_ = observer;
            return previous;
        }

        /*!
         * @brief 通过基类指针释放具体求解器及其独占资源。
         */
        virtual ~Solver() = default;
        /*!
         * @brief 建立与系数矩阵对应的求解状态。
         *
         * @details 各实现建立矩阵快照和算法工作区，并在同一矩阵上准备其预条件子。
         * 矩阵结构或系数变化后，先成功准备新系统再调用 apply()。
         *
         * @param[in] matrix 待准备的 CSR 方阵，附加条件由实现和所选预条件子规定。
         * @pre 外部矩阵写入已完成，求解器空闲。
         * @note CG、BiCGStab 和 Richardson 在重新准备开始时释放旧迭代状态。
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 从给定初值求解已准备的系统。
         *
         * @details 同一次调用从 x 的当前内容开始迭代。成功返回时，x 保存终止时的近似解，
         * 包括预算耗尽或递推中断时得到的中间结果。调用方依据报告决定是否接受该结果。
         *
         * @param[in] rhs 与准备矩阵对应的右端。
         * @param[in,out] x 已初始化的近似解，求解完成后覆盖为当前结果。
         * @pre 已成功 setup。向量与矩阵的阶数和设备一致，外部冲突访问已完成。
         * @return 含终止原因、轮数和最终真实残差的求解报告。
         */
        virtual SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) = 0;

    protected:
        /*!
         * @brief 将已有的迭代标量同步交给当前观察者。
         * @param[in] info 本次回调有效的事件快照。
         * @pre 观察者在调用期间存活，回调遵守无异常及禁止重入的约定。
         */
        void notifyIteration(const IterationInfo<T>& info) noexcept {
            if (observer_) {
                observer_->onIteration(info);
            }
        }

    private:
        IterationObserver<T>* observer_{}; //!< 借用、不随实例复制或移动传播。
    };
} // namespace emberfield
