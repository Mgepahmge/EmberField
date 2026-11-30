/**
 * @file include/Backend/Case/SolveSession.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将热模型的线性系统接入可复用求解器。
 *
 * @details 会话根据求解选项建立迭代组件和预条件器，按系统与版本组织准备及重复求解。当前解、残差报告和迭代观察数据用于
 * Case 层的阶段推进。
 *
 * Backend 决定何时替换矩阵相关资源，Core 完成具体数值迭代。调用方应依据返回状态判断当前结果是否进入后处理。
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
         *
         * @details 依据选项选择线性求解实现和预条件配置，并把可选迭代观察器交给求解器。矩阵、步长与初猜由之后的 prepare
         * 绑定，因此可用同一会话服务于一系列时间步。
         *
         * 观察器由外部持有，回调发生在求解期间。调用者需保持其有效，并确保回调不重入该求解会话。
         *
         * @param[in] options 已验证求解选项。
         * @param[in,out] observer 可空借用迭代观察者。
         * @pre 观察者存活覆盖会话，不重入。
         * @note 无；非法配置抛invalid_argument或length_error。
         * @code{.cpp}
         * SolveSession session(options, &observer);
         * @endcode
         */
        explicit SolveSession(LinearOptions options, IterationObserver<double>* observer = nullptr);
        ~SolveSession() noexcept; //!< 释放全部执行资源，无参数、额外前提或返回值。
        SolveSession(const SolveSession&) = delete; //!< 不复制绑定状态。
        SolveSession& operator=(const SolveSession&) = delete; //!< 不复制资源。
        /*!
         * @brief 把离散系统绑定为当前候选并初始化求解向量。
         *
         * @details
         * 以修订号和可选实际步长作为矩阵身份，任一发生变化时重新建立求解器和残差复核的设备上下文。调用方必须在矩阵数值、结构或设备发生影响复用的变化时提供新的身份。
         *
         * 会话按右端的设备与长度复用候选与残差向量。配置要求沿用上一步且 previous
         * 可用时复制该温度，否则清零。入口先撤销可求解状态， 只有准备全部成功后才能进入 solve。
         * @param[in] system 当前线性系统。
         * @param[in] revision 调用方维护的矩阵修订号。
         * @param[in] dt 参与缓存身份比较的实际时间步长，稳态传空值。
         * @param[in] previous 可选的已接受温度，若被采用须与右端设备及维度兼容。
         * @pre 同一修订号和步长只能复用兼容的系统矩阵。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * session.prepare(system, revision, dt, &previous);
         * const auto result = session.solve(system.rhs());
         * @endcode
         */
        void prepare(const systems::LinearSystem& system, std::size_t revision, std::optional<double> dt,
                     const Vector<double>* previous);
        /*!
         * @brief 求解当前右端并在会话内保存候选向量。
         *
         * @details
         * 底层迭代法使用 prepare
         * 设置的预条件、工作区与初猜。每次调用先撤销已有收敛标志，按实际终止状态重新标记。候选向量由会话持有，可通过
         * candidate 借用。
         *
         * 迭代报告收敛后可调用
         * projectAndCheck，在施加规定温度的最终候选上计算真实残差。调用者负责据此决定是否接受候选。
         * @param[in] rhs 与本次绑定系统匹配的设备右端向量。
         * @pre 当前候选已成功 prepare。
         * @return 含终止状态、迭代计数和残差信息的求解结果。
         * @throws std::logic_error 会话未就绪。
         *
         * @code{.cpp}
         * const auto result = session.solve(system.rhs());
         * @endcode
         */
        SolveResult<double> solve(const Vector<double>& rhs);
        /*!
         * @brief 投影规定温度并计算实际离散残差的二范数。
         *
         * @details
         * 以成对自由度和温度覆盖已收敛候选中的规定自由度。在投影后的温度上重新计算当前线性系统的右端减矩阵向量乘积，复用会话持有的残差空间。
         *
         * 返回值可与 tolerance 比较，验收的是后续将交付或推进的投影后状态。调用后 candidate
         * 引用的是更新后的向量，先前借出的底层指针可能失效。
         * @param[in] rhs 当前系统的设备右端。
         * @param[in] dofs 被规定温度约束的全局自由度。
         * @param[in] values 与 dofs 等长且同序的规定温度。
         * @pre 当前求解状态为 Converged。
         * @return 投影后真实残差的二范数。
         * @throws std::logic_error 会话未就绪或候选未收敛。
         *
         * @code{.cpp}
         * const auto residual = session.projectAndCheck(system.rhs(), dofs, values);
         * const auto accepted = std::isfinite(residual) && residual <= session.tolerance(system.rhs());
         * @endcode
         */
        double projectAndCheck(const Vector<double>& rhs, std::span<const std::uint64_t> dofs,
                               std::span<const double> values);
        /*!
         * @brief 按求解配置计算真实残差的验收阈值。
         *
         * @details
         * 用本会话的设备范数计算当前右端二范数，并乘以相对容限，再与绝对容限取较大者。右端范数为零时保留绝对容限。
         *
         * 可将阈值与投影后的真实残差一起用于判断当前热步是否接受。比较时应使用同一系统的右端，避免将不同尺度的残差与阈值混用。
         * @param[in] rhs 与当前准备状态兼容的设备右端向量。
         * @pre 当前会话已经成功 prepare。
         * @return max(绝对容限，相对容限乘以右端二范数)。
         * @throws std::logic_error 会话未就绪。
         *
         * @code{.cpp}
         * const auto threshold = session.tolerance(system.rhs());
         * @endcode
         */
        double tolerance(const Vector<double>& rhs);
        /*!
         * @brief 借用尚未提交的解，无参数。
         * @pre prepare成功。
         * @return 只读候选，存活至下次prepare。
         * @code{.cpp}
         * auto& x = session.candidate();
         * @endcode
         */
        const Vector<double>& candidate() const noexcept;

    private:
        struct Impl; //!< 独占的求解器、矩阵修订与工作区。
        std::unique_ptr<Impl> impl_; //!< 会话资源，外部不依赖实现布局。
    };
} // namespace emberfield::problem
