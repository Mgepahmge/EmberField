/**
 * @file include/Backend/Thermal/LinearSystem/StepPlan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 缓存固定步长和约束模式的后向 Euler 资源。
 *
 * @details 计划以空间矩阵、容量、步长和约束 DOF 为构建键，准备消元前后矩阵、历史乘法与约束掩码。下一次 build
 * 借用本步温度和载荷并创建新右端项。
 *
 * 该计划适用于矩阵、步长及约束位置固定而温度值随时间变化的情形，实例拥有可复用设备存储。
 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <memory>
/**
 * @brief 固定时间离散资源的内部执行组件。 */
namespace emberfield::systems::detail {
    /**
     * @class emberfield::systems::detail::BackwardEulerPlan
     * @brief 复用固定步长、矩阵和约束位置的后向欧拉系统资源。
     *
     * @details 从空间矩阵与容量矩阵构造未消元及已消元的矩阵，并为缩放容量建立独立 SpMV 计划。
     * 约束掩码在构造时固定。调用 build 时只提供变化的外载荷、历史温度和规定值，形成新的离散右端。
     *
     * @par 复用条件
     * 步长、矩阵系数、稀疏结构或被约束的自由度集合发生变化时需重建计划。
     * 约束值随时间变化时仍能复用，因为它只影响右端，固定矩阵的消元结构保持相同。
     *
     * @par 资源与失败
     * 计划独占可变的规定值暂存与库执行状态，同一实例须串行调用。
     * 成功返回的系统持有自己的矩阵和右端，可在后续调用或计划销毁后继续使用。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 两个矩阵是同设备的规范 CSR，且共享相同稀疏模式。
     * BackwardEulerPlan plan(spatial, capacity, dt, dofs);
     * const auto system = plan.build(load, previous, prescribed);
     * @endcode
     */
    class BackwardEulerPlan {
    public:
        /*!
         * @brief 创建固定系统资源。
         *
         * @details
         * 校验空间矩阵、容量、时间步长及约束自由度位置，再建立未消元的空间矩阵加缩放容量矩阵。为缩放后的容量矩阵建立历史项乘法资源，并固定约束掩码与消元后的系数矩阵。
         *
         * 所有矩阵存储归计划独立持有。相同步长、矩阵及约束位置下可以继续使用，即使载荷、历史温度和规定值随时间变化。更换这些固定输入时应新建计划。
         *
         * @throws std::invalid_argument 时间步长、矩阵模式、设备或约束位置不满足要求。
         * @throws std::overflow_error 矩阵组合中产生不可表示的系数。
         *
         * @param[in] spatial S。
         * @param[in] capacity M。
         * @param[in] dt 实际步长。
         * @param[in] dofs 有序唯一约束集合。
         * @pre 同设备global、规范含对角、同模式、dt正有限。
         * @note 无，保持原构建错误类别。
         * @code{.cpp}
         * BackwardEulerPlan p(s, m, dt, dofs);
         * @endcode
         */
        BackwardEulerPlan(const Matrix& spatial, const Matrix& capacity, double dt,
                          std::span<const std::uint64_t> dofs);
        /*!
         * @brief RAII释放，无参数无前提。
         * @note 无。
         * @code{.cpp}
         * {
         *     BackwardEulerPlan p(s, m, dt, dofs);
         * }
         * @endcode
         */
        ~BackwardEulerPlan() noexcept;
        BackwardEulerPlan(const BackwardEulerPlan&) = delete; //!< 独占执行状态。
        BackwardEulerPlan& operator=(const BackwardEulerPlan&) = delete; //!< 不复制。
        /*!
         * @brief 从未消元A0重建本次右端，返回独立拥有的系统。
         *
         * @details
         * 核对当前载荷和历史温度，通过固定的缩放容量乘法生成历史项，再叠加外载荷。将本次规定值展为对应约束位置的设备数组，借助未消元矩阵计算自由行的右端校正。
         *
         * 复用已消元的系数结构及乘法计划。返回值持有自己的矩阵与右端，之后的调用可以使用新的历史温度而无需保留本次输入。实例持有可写规定值暂存，调用应串行。
         *
         * @throws std::invalid_argument 向量或规定值不符合固定计划。
         * @throws std::overflow_error 右端组合或消元产生非有限值。
         *
         * @param[in] load 当前外载。
         * @param[in] previous 已验证历史温度。
         * @param[in] prescribed 当前g。
         * @pre 同形同设备，g长度等于固定集合；历史g由调用层检查。
         * @return 完整独立系统；参数或数值失败不发布。
         * @code{.cpp}
         * auto system = plan.build(f, old, g);
         * @endcode
         */
        LinearSystem build(const Vector<double>& load, const Vector<double>& previous,
                           std::span<const double> prescribed);

    private:
        struct Impl; //!< 固定矩阵、掩码、规定值暂存、M/dt执行资源。
        std::unique_ptr<Impl> impl_; //!< 独占可变设备描述符。
    };
} // namespace emberfield::systems::detail
