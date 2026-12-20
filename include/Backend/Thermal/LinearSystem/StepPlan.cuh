/**
 * @file include/Backend/Thermal/LinearSystem/StepPlan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 复用固定矩阵、步长与约束编号的后向 Euler 准备结果。
 *
 * @details 计划提前建立消元矩阵及 M/dt 乘法资源。每次构造系统时重算历史项和当前规定温度对应的右端。
 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <memory>

/**
 * @brief 固定时间离散资源的内部执行组件。 */
namespace emberfield::systems::detail {
    /**
     * @class emberfield::systems::detail::BackwardEulerPlan
     * @brief 管理同一时间步长及约束集合的可复用执行计划。
     *
     * @details 构造先验证空间与容量矩阵，再形成未消元矩阵、消元后的矩阵以及 M/dt 的乘法上下文。
     * 约束编号保存在计划中，同时生成设备掩码。建立后不再借用输入矩阵与约束数组。
     * 更换矩阵、时间步长或约束编号时需重新建立计划。
     *
     * @par 每步输入与生命周期
     * 当前载荷、已接受温度以及当前规定值可随步更新。build() 使用未消元矩阵修正右端，
     * 同时返回消元矩阵的独立副本。计划独占设备暂存，同一实例须串行调用。
     * 构造失败自动清理候选资源。build() 失败可能修改暂存区，下一次调用会重新载入规定值。
     *
     *
     * @par 使用示例
     * 输入均在当前设备上。回调求解并验收第一步，返回在下一次构造期间仍有效的温度向量。
     * @code{.cpp}
     * #include <Backend/Thermal/LinearSystem/StepPlan.cuh>
     *
     * emberfield::systems::LinearSystem buildTwoSteps(
     *     const emberfield::systems::Matrix& spatial, const emberfield::systems::Matrix& capacity,
     *     const emberfield::Vector<double>& firstLoad, const emberfield::Vector<double>& secondLoad,
     *     const emberfield::Vector<double>& initial, std::span<const std::uint64_t> dofs,
     *     std::span<const double> firstPrescribed, std::span<const double> secondPrescribed,
     *     const emberfield::Vector<double>& (*solveAndAccept)(const emberfield::systems::LinearSystem&)) {
     *     emberfield::systems::detail::BackwardEulerPlan plan(spatial, capacity, 0.1, dofs);
     *     const auto first = plan.build(firstLoad, initial, firstPrescribed);
     *     const auto& accepted = solveAndAccept(first);
     *     return plan.build(secondLoad, accepted, secondPrescribed);
     * }
     * @endcode
     */
    class BackwardEulerPlan {
    public:
        /*!
         * @brief 建立固定步长的时间积分与消元计划。
         *
         * @details 检查矩阵模式和步长，组合系统矩阵后，用零规定值建立与约束位置关联的消元矩阵，保存 M/dt
         * 计划和可写规定值缓存。
         *
         * @par 固定条件与准备顺序
         * 先校验输入方阵、CSR 模式及正有限步长，再按同一模式组合 K + M/dt。
         * 未消元矩阵保留用于以后计算自由行的约束修正。以固定编号与零规定值构造消元矩阵，
         * 用于以后各步返回。保存 M/dt 的乘法资源及约束掩码，构造完成后即可释放输入矩阵与编号数组。
         * 当系数、步长或约束编号变化时，需要构造匹配的新计划。
         *
         * @param[in] spatial 当前设备上的非空规范 CSR 方阵，每行有对角条目，系数有限。
         * @param[in] capacity 与空间矩阵同模式、同阶的容量矩阵。
         * @param[in] dt 正有限时间步长，单位 s。
         * @param[in] dofs 严格递增的零基约束自由度编号，可为空。
         * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
         * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
         * @throws CudaError 设备运算或数据传输失败。
         * @throws std::overflow_error 组合矩阵系数不可表示。
         */
        BackwardEulerPlan(const Matrix& spatial, const Matrix& capacity, double dt,
                          std::span<const std::uint64_t> dofs);
        /*!
         * @brief 释放所持矩阵、执行计划及设备暂存。
         */
        ~BackwardEulerPlan() noexcept;
        BackwardEulerPlan(const BackwardEulerPlan&) = delete; //!< 独占执行状态。
        BackwardEulerPlan& operator=(const BackwardEulerPlan&) = delete; //!< 不复制。
        /*!
         * @brief 生成与当前输入对应的消元系统。
         *
         * @details
         * 更新设备规定值，计算历史项及载荷，再以固定掩码和未消元矩阵修正右端。输出矩阵复制自已保存的消元矩阵，可在计划之外独立使用。
         *
         * @par 每步计算及写回
         * 1. 校验本步载荷和历史温度，并按固定编号将本步规定值填入全长暂存，其余位置置零。
         * 2. 通过已建乘法计划计算 M/dt 作用于历史温度的结果，叠加本步载荷。
         * 3. 用未消元矩阵扣除本步规定列的贡献，写入规定行的右端值。设备校验成功后返回独立系统。
         *
         * 本次调用复用矩阵、乘法描述符和约束掩码，仍分配历史项与右端向量，并复制已消元矩阵给返回值。
         * 数值失败时计划可用于下一次调用，下一次会重载规定值。调用方在求解验收后再推进时间状态。
         *
         * @param[in] load 当前外载荷。
         * @param[in] previous 上一接受步的温度，调用层负责验证历史温度与其约束的一致性。
         * @param[in] prescribed 按构造时的约束编号顺序给出的有限温度。
         * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。 向量等阶且同一计划串行使用。
         * @return 独立持有矩阵和本步右端的系统。
         * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
         * @throws CudaError 设备运算或数据传输失败。
         * @throws std::overflow_error 历史项或消元右端不可表示。
         */
        LinearSystem build(const Vector<double>& load, const Vector<double>& previous,
                           std::span<const double> prescribed);

    private:
        struct Impl; //!< 固定矩阵、掩码、规定值暂存、M/dt执行资源。
        std::unique_ptr<Impl> impl_; //!< 独占可变设备描述符。
    };
} // namespace emberfield::systems::detail
