/**
 * @file include/Backend/Thermal/LinearSystem/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造及检查热传导离散系统。
 *
 * @details 由空间项和容量项建立稳态或瞬态系统，按规定温度修改方程，另行提供温度场检查和投影。
 */

#pragma once
#include <Backend/FEM/Assembly/Operations.cuh>

/**
 * @namespace emberfield::systems
 * @brief 提供热系统构造、温度状态校验和约束消元。
 */
namespace emberfield::systems {
    /*!
     * @brief 复制温度并覆盖规定自由度。
     *
     * @details 先检查整个输入温度场，再校验并上传编号与规定值，在新副本上覆盖约束位置。约束为空时仍返回副本。
     *
     * @par 投影与历史验收
     * 投影可用于生成满足规定温度的初始状态。原温度向量的每项在覆盖前都须经过有限性和非负检查。
     * 约束位置原先可与规定值不同，非约束位置沿用输入。需要检查一个已接受状态是否满足规定值时，
     * 可调用 validateTemperatureState()。
     *
     * @param[in] state 非空且全部有限、非负的绝对温度向量。
     * @param[in] dofs 严格递增、互不重复且在向量范围内的零基自由度编号，可为空。
     * @param[in] values 与编号逐项对应的规定温度，单位 K。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @return 拥有独立分配的投影结果。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     */
    [[nodiscard]] Vector<double> projectTemperatureState(const Vector<double>& state,
                                                         std::span<const std::uint64_t> dofs,
                                                         std::span<const double> values);
    /*!
     * @brief 验证温度场的物理范围及约束值。
     *
     * @details 检查全部分量有限且非负，并对受约束自由度执行精确数值比较。设备校验失败时报告输入无效。
     *
     * @par 约束匹配
     * 先校验两组主机数组长度相等，编号严格递增且在范围内，规定值有限且非负。
     * 再将编号和值送往设备，核对每项温度及相应约束。空约束仍检查全部温度的物理范围。
     * 该检查要求规定位置与给定值精确相等，调用方应提供对应历史时刻的规定温度。
     *
     * @param[in] state 待检查的非空绝对温度向量。
     * @param[in] dofs 严格递增、互不重复且在向量范围内的零基自由度编号，可为空。
     * @param[in] values 与编号逐项对应的规定温度，单位 K。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     */
    void validateTemperatureState(const Vector<double>& state, std::span<const std::uint64_t> dofs,
                                  std::span<const double> values);
    using Matrix = assembly::Matrix; //!< 64位规范CSR。
    /*!
     * @brief 核查空间矩阵及载荷是否满足系统输入契约。
     *
     * @details 分别验证矩阵结构和数值，以及载荷的阶数、设备和有限性。检查在设备上执行，输入保持只读。
     *
     * @par 结构与状态
     * 按行检查列索引是否有序且唯一，确认所有行都有对角条目，并检查系数和载荷有限性。
     * 检查使用设备侧状态并同步读取结果，可用于验证装配输出是否能进入系统构造。
     * 矩阵的正定性、边界锚定及载荷相容性由相应的上层流程判断。
     *
     * @param[in] spatial 当前设备上的非空规范 CSR 方阵，每行有对角条目，系数有限。
     * @param[in] load 等阶有限载荷。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     */
    void validateSystemValues(const Matrix& spatial, const Vector<double>& load);
    class LinearSystem;

    namespace detail {
        class SystemAccess;
    }

    /**
     * @class emberfield::systems::LinearSystem
     * @brief 持有可交给线性求解器的系数矩阵及等阶右端。
     *
     * @details 系统工厂提交成对的矩阵和载荷。稳态入口保存空间系统的副本，时间步入口组合空间及容量项。
     * 规定温度消元返回新的完整系统。矩阵的行列与右端沿用装配编号，结果可独立于源系统使用。
     *
     * @par 借用与求解
     * matrix() 与 rhs() 借出的引用依赖系统对象存活。求解器在准备阶段接收矩阵，
     * 调用方另行管理解向量与初值。系数变化时应重新准备求解器。
     *
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Thermal/LinearSystem/Operations.cuh>
     *
     * emberfield::systems::LinearSystem constrainSteadySystem(
     *     const emberfield::systems::Matrix& spatial, const emberfield::Vector<double>& load,
     *     std::span<const std::uint64_t> dofs, std::span<const double> values) {
     *     const auto original = emberfield::systems::buildSteadySystem(spatial, load);
     *     return emberfield::systems::applyDirichlet(original, dofs, values);
     * }
     * @endcode
     */
    class LinearSystem {
    public:
        /*!
         * @brief 借用系统的系数矩阵。
         * @return 系统对象持有的只读 CSR 引用。
         */
        [[nodiscard]] const Matrix& matrix() const noexcept { return matrix_; }

        /*!
         * @brief 借用求解右端。
         * @return 系统对象持有的只读向量引用。
         */
        [[nodiscard]] const Vector<double>& rhs() const noexcept { return rhs_; }

    private:
        friend class detail::SystemAccess;

        /*!
         * @brief 接管完整候选。
         * @param[in] matrix 矩阵。
         * @param[in] rhs 右端。
         * @pre 同维同设备且有效。
         * @note 无返回。
         */
        LinearSystem(Matrix matrix, Vector<double> rhs) : matrix_(std::move(matrix)), rhs_(std::move(rhs)) {}

        Matrix matrix_; //!< 拥有矩阵及完整稀疏图。
        Vector<double> rhs_; //!< 拥有全维度右端项。
    };

    /*!
     * @brief 构造独立的稳态线性系统。
     *
     * @details 先检查空间矩阵和载荷的结构、设备与有限性，再复制两者。调用方可随后单独施加规定温度。
     *
     * @par 构造结果
     * 空间矩阵可包含已装配的导热和对流项，载荷可包含源、通量和环境温度项。
     * 入口保存当前完整稀疏模式。后续施加规定温度时，可基于该未消元结果保留结构并重建右端。
     *
     * @param[in] spatial 当前设备上的非空规范 CSR 方阵，每行有对角条目，系数有限。
     * @param[in] load 与矩阵等阶的有限载荷，单位 W。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @return 持有输入副本的系统。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     */
    [[nodiscard]] LinearSystem buildSteadySystem(const Matrix& spatial, const Vector<double>& load);
    /*!
     * @brief 按给定实际步长构造后向 Euler 系统。
     *
     * @details 验证两矩阵模式完全一致，在独立候选中计算 A = K + M/dt。复用本次生成的 M/dt 乘法上下文，形成 b = f +
     * (M/dt)*Tprev。成功后返回完整系统，可继续施加本步的规定温度。
     *
     * @par 输入与计算顺序
     * 1. 校验正有限步长、两矩阵的规范 CSR 结构及向量。两个矩阵的行偏移和列索引须逐项一致。
     * 2. 复制输入矩阵并缩放容量系数。按对应存储槽相加得到 A，保留原 CSR 模式。
     * 3. 为缩放后的容量矩阵建立乘法计划，将历史温度映射为历史载荷，再叠加本步外载荷。
     *    设备检查通过后，矩阵和右端一起返回。候选数值异常不会发布部分系统。
     *
     * @par 历史状态和复用
     * 历史温度按完整自由度排序。该入口检查尺寸、设备和有限性，
     * 相对于上一步规定值的物理状态检查由时间推进调用层完成。
     * 固定矩阵、步长和约束集合的多步计算可由 BackwardEulerPlan 复用准备结果。
     *
     * @param[in] spatial 当前设备上的非空规范 CSR 方阵，每行有对角条目，系数有限。
     * @param[in] capacity 与空间矩阵具有相同 CSR 偏移和列索引的有限容量矩阵。
     * @param[in] load 本步载荷。
     * @param[in] previous 等阶有限历史温度。
     * @param[in] timeStep 实际正有限时间步长，单位 s。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @return 独立拥有组合矩阵及右端的系统。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     * @throws std::overflow_error 组合矩阵或右端数值不可表示。
     */
    [[nodiscard]] LinearSystem buildBackwardEulerSystem(const Matrix& spatial, const Matrix& capacity,
                                                        const Vector<double>& load, const Vector<double>& previous,
                                                        double timeStep);
    /*!
     * @brief 保持 CSR 模式并施加规定温度。
     *
     * @details
     * 生成约束掩码和规定值。自由行的右端扣除规定列所对应的贡献，规定行置单位对角并写入规定值，其余受影响的系数保持结构位置并写零。
     *
     * @par 从原系统消元
     * 用未消元矩阵计算每个自由行受规定列影响的右端修正，然后把对应列系数写零。
     * 规定行的对角写 1，其余槽写零。结果与源系统使用相同的行偏移和列索引，零值留在原槽位。
     * 空约束时返回独立结果。若同一方程在后续时刻采用新的规定值，应从未消元系统重建，
     * 以便右端修正仍能读取原规定列系数。
     *
     * 例如两行系统的第一行为 4*T0 - T1 = 10，若规定 T1 = 300 K，
     * 自由行的右端变为 310，原 T1 列槽写零，规定行变为 T1 = 300。
     *
     * @param[in] system 待消元且满足已构建系统契约的方程。
     * @param[in] dofs 严格递增、互不重复且在向量范围内的零基自由度编号，可为空。
     * @param[in] values 与编号逐项对应的规定温度，单位 K。
     * @pre 矩阵及向量采用当前设备上的全局存储，外部写入已完成。
     * @return 独立拥有消元矩阵和修正右端的系统。
     * @throws std::invalid_argument 输入的形状、设备、结构或数值违反约束。
     * @throws CudaError 设备运算或数据传输失败。
     * @throws std::overflow_error 消元结果不可表示。
     */
    [[nodiscard]] LinearSystem applyDirichlet(const LinearSystem& system, std::span<const std::uint64_t> dofs,
                                              std::span<const double> values);
} // namespace emberfield::systems
