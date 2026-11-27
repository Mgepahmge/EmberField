/** @file SolveSession.cuh @brief 内存算例的线性求解、投影与真实残差复核会话。 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <memory>
namespace emberfield::problem {
    /** @brief 保存可复用求解器、接受检查计划和工作向量，不访问文件或终端。
     * @details 同实例串行使用；prepare失败后必须重新prepare成功才能求解；数值失败不改写调用方历史状态。
     * @code SolveSession session(options); session.prepare(system,0,{},nullptr); auto
     * report=session.solve(system.rhs()); @endcode */
    class SolveSession {
    public:
        /** @brief 创建固定配置会话。@param options 已验证求解选项。@param observer 可空借用迭代观察者。
         * @pre 观察者存活覆盖会话，不重入。@note 无；非法配置抛invalid_argument或length_error。
         * @code SolveSession session(options,&observer); @endcode */
        explicit SolveSession(LinearOptions options, IterationObserver<double>* observer = nullptr);
        ~SolveSession() noexcept; ///< 释放全部执行资源，无参数、额外前提或返回值。
        SolveSession(const SolveSession&) = delete; ///< 不复制绑定状态。
        SolveSession& operator=(const SolveSession&) = delete; ///< 不复制资源。
        /** @brief 按矩阵修订和实际步长复用setup，准备初猜。
         * @param system 候选线性系统。@param revision 不可变矩阵修订。@param dt 实际步长或稳态空值。
         * @param previous 可空历史状态。@pre 修订和步长唯一标识当前系统矩阵；向量同源同设备。
         * @note 无；失败不提交历史状态。@code session.prepare(system,revision,dt,&old); @endcode */
        void prepare(const systems::LinearSystem& system, std::size_t revision, std::optional<double> dt,
                     const Vector<double>* previous);
        /** @brief 求解内部候选。@param rhs 右端项。@pre prepare成功且同系统。@return 原始求解报告。
         * @code auto result=session.solve(system.rhs()); @endcode */
        SolveResult<double> solve(const Vector<double>& rhs);
        /** @brief 规定值投影并用真实残差复核。
         * @param rhs 原系统右端。@param dofs 约束编号。@param values 规定值。
         * @pre 当前候选求解成功，约束同系统。@return 复核残差；数值超标通过返回值判断。
         * @code auto residual=session.projectAndCheck(rhs,dofs,g); @endcode */
        double projectAndCheck(const Vector<double>& rhs, std::span<const std::uint64_t> dofs,
                               std::span<const double> values);
        /** @brief 同求解器选项计算阈值。@param rhs 原右端。@pre prepare成功。@return 停止阈值。
         * @code auto tol=session.tolerance(rhs); @endcode */
        double tolerance(const Vector<double>& rhs);
        /** @brief 借用尚未提交的解，无参数。@pre prepare成功。@return 只读候选，存活至下次prepare。
         * @code auto& x=session.candidate(); @endcode */
        const Vector<double>& candidate() const noexcept;

    private:
        struct Impl; ///< 独占的求解器、矩阵修订与工作区。
        std::unique_ptr<Impl> impl_; ///< 会话资源，外部不依赖实现布局。
    };
} // namespace emberfield::problem
