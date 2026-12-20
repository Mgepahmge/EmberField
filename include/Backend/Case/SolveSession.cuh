/**
 * @file include/Backend/Case/SolveSession.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理算例线性求解器、预条件资源和候选温度的残差复核。
 *
 * @details
 * SolveSession 根据线性选项创建求解器，并按矩阵修订与实际步长复用 setup
 * 结果。投影与真实残差计算独立于求解器的收敛状态，由调用方决定是否接受候选解。
 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <memory>

namespace emberfield::problem {
    /**
     * @class emberfield::problem::SolveSession
     * @brief 独占一个算例的线性求解和真实残差复核资源。
     *
     * @details
     * 构造时固定方法、预条件类型、容差及初猜策略。prepare()
     * 绑定系统矩阵并选择初猜。求解时借用当前系统右端，候选温度写入会话内部向量。收敛后用 projectAndCheck()
     * 将规定温度恢复为精确约束值，并计算投影后的二范数残差。
     *
     * 修订号和可选实际步长构成 setup
     * 复用键。调用者负责在同一键下保持矩阵不变。会话可重复准备不同右端并复用设备缓冲，但调用需串行。观察者由调用方持有且须覆盖订阅期。候选引用须在会话有效期内使用，后续操作可更新其内容。
     *
     * @par 接受结果与历史温度
     *
     * 投影会覆盖候选的规定温度槽，因此接受检查使用投影后的向量。读取候选并复制到历史前态前，需同时满足求解状态收敛、复核残差有限以及不超过阈值。独立会话可用于同一矩阵的多个右端，每次先
     * prepare() 来明确重设初猜。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <cmath>
     *
     * std::optional<emberfield::Vector<double>> solveConstantSystem(
     *     const emberfield::systems::LinearSystem& system,
     *     const emberfield::problem::LinearOptions& options,
     *     std::span<const std::uint64_t> dofs,
     *     std::span<const double> values) {
     *     emberfield::problem::SolveSession session(options);
     *     session.prepare(system, 0, std::nullopt, nullptr);
     *     const auto result = session.solve(system.rhs());
     *     if (result.status_ != emberfield::SolveStatus::Converged) {
     *         return std::nullopt;
     *     }
     *
     *     const double residual = session.projectAndCheck(system.rhs(), dofs, values);
     *     if (!std::isfinite(residual) || residual > session.tolerance(system.rhs())) {
     *         return std::nullopt;
     *     }
     *     return session.candidate();
     * }
     * @endcode
     */
    class SolveSession {
    public:
        /*!
         * @brief 按算例配置创建迭代求解器并订阅可选观察者。
         *
         * @details
         * 将算例选项转换为 CG 或 BiCGStab 选项，并选择恒等、对角或分块预条件动作。预条件器针对具体矩阵的 setup 延迟到
         * prepare()。
         *
         * @param[in] options 经过算例校验的线性求解、预条件和初猜配置。
         * @param[in,out] observer 可空的迭代观察者，须覆盖会话内求解调用。
         * @throws std::length_error 迭代上限或分块局部扫描次数超出 int 范围。
         * @throws std::invalid_argument 预条件类型或配置无效，例如 CG 搭配单向 SOR。
         */
        explicit SolveSession(LinearOptions options, IterationObserver<double>* observer = nullptr);
        ~SolveSession() noexcept; //!< 释放全部执行资源，无参数、额外前提或返回值。
        SolveSession(const SolveSession&) = delete; //!< 不复制绑定状态。
        SolveSession& operator=(const SolveSession&) = delete; //!< 不复制资源。
        /*!
         * @brief 绑定当前矩阵执行资源，并为本次求解设置初猜。
         *
         * @details
         * 先撤销旧候选的就绪和收敛状态。矩阵修订号或实际步长变化时重建求解 setup
         * 和复核计划。候选及残差工作向量在尺寸、设备相同时复用。仅在选择 PreviousStep
         * 且提供前态时复制前态，其余情况清零。成功结束后允许 solve()。
         *
         * @par 矩阵修订与就绪状态
         *
         * 修订只标识矩阵更新，右端发生变化时可以继续使用原修订和实际步长。准备过程中先置为未就绪，资源初始化或前态复制失败后应以有效输入再次调用
         * prepare()。当前候选和残差工作区可跨成功调用继续使用。
         *
         * @param[in] system 待解系统，用其矩阵建立计划，用右端确定向量大小和设备。
         * @param[in] revision 调用方管理的矩阵修订号。
         * @param[in] dt 瞬态实际步长，稳态为空。
         * @param[in] previous 可空的同尺寸、同设备历史温度。
         * @pre 相同 revision 和 dt 对应同一矩阵。
         * @throws std::invalid_argument 矩阵、预条件参数或初猜形状与设备不相容。
         * @throws CudaError 设备资源或向量操作失败。
         */
        void prepare(const systems::LinearSystem& system, std::size_t revision, std::optional<double> dt,
                     const Vector<double>* previous);

        /*!
         * @brief 为一个独立线性子问题准备求解，限制其绝对残差目标。
         *
         * @details 计算当前右端二范数，取 min(ceiling, max(atol, rtol*||rhs||₂))
         * 作为实际阈值。本次内部求解器使用等效绝对容差。每次重新绑定矩阵和预条件器，
         * 上次矩阵修订失效。实际阈值不变时可复用求解器对象。后续常规 prepare 恢复原容差设置。
         *
         * 使用 PreviousStep 策略时复制 previous 至内部候选，否则清零初猜。
         * 成功返回后可执行 solve，再使用 projectAndCheck 重算投影后真实残差。
         * 准备失败后须重新准备，才能再次求解。
         *
         * @param[in] system 当前已消元冻结系统，矩阵与右端同设备。
         * @param[in] previous 供 PreviousStep 策略使用的同维、同设备温度。
         * @param[in] ceiling 正有限的绝对残差上限，热问题中单位 W。
         * @return 本次求解和投影复核共同使用的非负阈值。
         * @throws std::invalid_argument 残差上限或输入设备、形状非法。
         * @throws std::overflow_error 冻结系统右端范数不可表示。
         * @throws CudaError 设备准备、复制或范数计算失败。
         *
         * @par 使用示例
         * @code{.cpp}
         * const auto target = session.prepareCapped(frozen, current, linearCeiling);
         * const auto report = session.solve(frozen.rhs());
         * if (report.status_ == emberfield::SolveStatus::Converged) {
         *     const auto checked = session.projectAndCheck(frozen.rhs(), dofs, prescribed);
         *     if (std::isfinite(checked) && checked <= target) {
         *         consumeLinearCandidate(session.candidate());
         *     }
         * }
         * @endcode
         * consumeLinearCandidate 由调用方提供，须在下次修改会话前完成。
         */
        double prepareCapped(const systems::LinearSystem& system, const Vector<double>& previous, double ceiling);
        /*!
         * @brief 从当前候选初猜开始求解，并记录是否收敛。
         *
         * @details
         * 每次调用先清除收敛标记，再将求解结果写入候选向量。只有结果状态为 Converged
         * 才允许投影复核。若直接重复调用，以上一次保留的向量为起点。
         *
         * @param[in] rhs 与 prepare() 所绑定矩阵相容的右端。
         * @return 迭代次数、收敛状态和求解器报告的残差。
         * @throws std::logic_error 尚未成功准备。
         * @throws std::invalid_argument 右端与当前系统不相容。
         * @throws CudaError 设备求解操作失败。
         */
        SolveResult<double> solve(const Vector<double>& rhs);
        /*!
         * @brief 将候选温度投影到规定值并重算真实残差。
         *
         * @details
         * 把规定温度写入候选解对应槽位，再用已绑定的实际系统矩阵计算 b − Ax
         * 并取二范数。该入口返回数值，接受判断由调用方结合 tolerance() 执行。
         *
         * @par 两次残差的含义
         *
         * 求解结果中的残差对应迭代结束的候选。规定温度投影之后，保持实际用于求解的系统矩阵和右端来重新计算残差，以核对最终要保留的向量。多次调用将反复使用投影后的候选。
         *
         * @param[in] rhs 当前系统右端。
         * @param[in] dofs 受约束全局编号。
         * @param[in] values 与 dofs 同序的规定温度，单位 K。
         * @return 投影后真实残差的二范数。
         * @throws std::logic_error 当前候选未准备或未收敛。
         * @throws std::invalid_argument 向量或温度约束不合法。
         * @throws CudaError 投影或残差计算失败。
         */
        double projectAndCheck(const Vector<double>& rhs, std::span<const std::uint64_t> dofs,
                               std::span<const double> values);
        /*!
         * @brief 求当前右端对应的残差接受阈值。
         * @param[in] rhs 与已准备矩阵相容的右端。
         * @return 绝对容差与相对容差乘右端二范数两者中的较大值。
         * @throws std::logic_error 尚未成功准备。
         * @throws CudaError 设备范数计算失败。
         */
        double tolerance(const Vector<double>& rhs);
        /*!
         * @brief 借用内部候选温度向量。
         * @return 当前候选存储的引用。后续准备、求解和投影会更新其内容。
         */
        const Vector<double>& candidate() const noexcept;

    private:
        struct Impl; //!< 独占的求解器、矩阵修订与工作区。
        std::unique_ptr<Impl> impl_; //!< 会话资源，外部不依赖实现布局。
    };
} // namespace emberfield::problem
