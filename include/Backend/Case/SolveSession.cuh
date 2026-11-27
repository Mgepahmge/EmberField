/**
 * @file include/Backend/Case/SolveSession.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 内存算例的线性求解、投影与真实残差复核会话。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <memory>
namespace emberfield::problem {
    /**
     * @class emberfield::problem::SolveSession
     * @brief 为热算例复用线性求解资源并维护本次候选解。
     *
     * @details
     * 将候选系统绑定到已配置的求解器，准备初值，保存候选解以及投影和接受残差检查所需的资源。由上层会话决定何时接受候选。
     *
     * @par 复用键
     * prepare
     * 用矩阵修订和实际步长识别已准备的矩阵。相同键须对应同一离散矩阵。右端项变化可以复用矩阵资源，修改步长或修订时重新准备。
     *
     * @par 调用顺序与失败
     * prepare 成功后以同一系统的右端项调用 solve。收敛后用 projectAndCheck 投影规定温度并计算真实残差，再与 tolerance
     * 的结果比较。prepare 失败后须重新成功准备。candidate 借用内部向量，访问须发生在下一次 prepare
     * 前。观察者由调用方持有，同一实例须串行调用。
     *
     *
     * @par 使用示例
     * @code{.cpp}
     * // options 为已验证的选项，system 是已经构建的稳态系统。
     * emberfield::problem::SolveSession session(options);
     * session.prepare(system, 0, {}, nullptr);
     * const auto result = session.solve(system.rhs());
     * if (result.status_ == emberfield::SolveStatus::Converged) {
     *     const auto residual = session.projectAndCheck(system.rhs(), constrainedDofs, prescribedValues);
     *     if (std::isfinite(residual) && residual <= session.tolerance(system.rhs())) {
     *         const auto& temperature = session.candidate();
     *         // 在下一次 prepare 前使用 temperature。
     *     }
     * }
     * @endcode
     */
    class SolveSession {
    public:
        /*!
         * @brief 创建固定配置会话。
         * @param[in] options 已验证求解选项。
         * @param[in,out] observer 可空借用迭代观察者。
         * @pre 观察者存活覆盖会话，不重入。
         * @note 无；非法配置抛invalid_argument或length_error。
         * @code
         * SolveSession session(options,&observer);
         * @endcode
         */
        explicit SolveSession(LinearOptions options, IterationObserver<double>* observer = nullptr);
        ~SolveSession() noexcept; //!< 释放全部执行资源，无参数、额外前提或返回值。
        SolveSession(const SolveSession&) = delete; //!< 不复制绑定状态。
        SolveSession& operator=(const SolveSession&) = delete; //!< 不复制资源。
        /*!
         * @brief 按矩阵修订和实际步长复用setup，准备初猜。
         * @param[in] system 候选线性系统。
         * @param[in] revision 不可变矩阵修订。
         * @param[in] dt 实际步长或稳态空值。
         * @param[in] previous 可空历史状态。
         * @pre 修订和步长唯一标识当前系统矩阵；向量同源同设备。
         * @note 无；失败不提交历史状态。
         * @code
         * session.prepare(system,revision,dt,&old);
         * @endcode
         */
        void prepare(const systems::LinearSystem& system, std::size_t revision, std::optional<double> dt,
                     const Vector<double>* previous);
        /*!
         * @brief 求解内部候选。
         * @param[in] rhs 右端项。
         * @pre prepare成功且同系统。
         * @return 原始求解报告。
         * @code
         * auto result=session.solve(system.rhs());
         * @endcode
         */
        SolveResult<double> solve(const Vector<double>& rhs);
        /*!
         * @brief 规定值投影并用真实残差复核。
         * @param[in] rhs 原系统右端。
         * @param[in] dofs 约束编号。
         * @param[in] values 规定值。
         * @pre 当前候选求解成功，约束同系统。
         * @return 复核残差；数值超标通过返回值判断。
         * @code
         * auto residual=session.projectAndCheck(rhs,dofs,g);
         * @endcode
         */
        double projectAndCheck(const Vector<double>& rhs, std::span<const std::uint64_t> dofs,
                               std::span<const double> values);
        /*!
         * @brief 同求解器选项计算阈值。
         * @param[in] rhs 原右端。
         * @pre prepare成功。
         * @return 停止阈值。
         * @code
         * auto tol=session.tolerance(rhs);
         * @endcode
         */
        double tolerance(const Vector<double>& rhs);
        /*!
         * @brief 借用尚未提交的解，无参数。
         * @pre prepare成功。
         * @return 只读候选，存活至下次prepare。
         * @code
         * auto& x=session.candidate();
         * @endcode
         */
        const Vector<double>& candidate() const noexcept;

    private:
        struct Impl; //!< 独占的求解器、矩阵修订与工作区。
        std::unique_ptr<Impl> impl_; //!< 会话资源，外部不依赖实现布局。
    };
} // namespace emberfield::problem
