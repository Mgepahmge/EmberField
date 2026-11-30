/**
 * @file include/Backend/Thermal/LinearSystem/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造和验证可求解的热传导线性系统。
 *
 * @details 入口检查 CSR 模式、载荷及温度向量，调度稳态、后向 Euler 或规定温度消元。后向 Euler 用相同 CSR
 * 模式组合空间与容量项， 再形成历史和当前载荷。
 *
 * 候选矩阵及右端项在验证成功后以独立系统发布。时变工作流可通过专用计划重用固定消元数据。
 */
/**
 * @namespace emberfield::systems::detail
 * @brief 固定时间离散资源的内部执行组件。
 */

#pragma once
#include <Backend/FEM/Assembly/Operations.cuh>
/**
 * @brief 与网格、材料和求解器解耦的设备线性系统运算。 */
namespace emberfield::systems {
    /*!
     * @brief 复制温度场并覆盖规定自由度。
     *
     * @details
     * 先检查原温度场的有限性与非负性，再确认约束有序唯一，值和编号长度一致。将原向量复制后，仅在设备上更新受约束的位置。
     *
     * 空约束也为调用方提供独立副本。该操作只得到符合本步规定值的状态，物理历史由会话决定何时接受。
     * @param[in] state 全维候选温度。
     * @param[in] dofs 严格递增编号。
     * @param[in] values 非负有限规定值。
     * @pre 候选温度有限非负且为当前设备global。
     * @return 独立副本，输入不变。
     * @throws std::invalid_argument 形状、编号或温度错误；资源/CUDA异常传播。
     *
     * @code{.cpp}
     * previous = projectTemperatureState(solution, dofs, g);
     * @endcode
     */
    [[nodiscard]] Vector<double> projectTemperatureState(const Vector<double>& state,
                                                         std::span<const std::uint64_t> dofs,
                                                         std::span<const double> values);
    /*!
     * @brief 核对温度向量的物理范围与规定值。
     *
     * @details
     * 验证非空向量、设备内存与约束数组，并检查规定 DOF 严格递增且每项为有限非负 K
     * 值。设备端随后检查全场温度及约束处的值是否匹配。
     *
     * 此入口只读取温度，不进行投影或修改。由 Kernel 写入的数值标志同步回读，作为调用约束异常传播。
     * @param[in] state 完整绝对温度。
     * @param[in] dofs 严格递增约束编号。
     * @param[in] values 等长非负有限值。
     * @pre 当前设备global，非空，温度有限非负；约束值必须精确匹配。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * validateTemperatureState(previous, dofs, g);
     * @endcode
     */
    void validateTemperatureState(const Vector<double>& state, std::span<const std::uint64_t> dofs,
                                  std::span<const double> values);
    using Matrix = assembly::Matrix; //!< 64位规范CSR。
    /*!
     * @brief 无复制校验空间矩阵及载荷。
     *
     * @details
     * 先核对空间矩阵非空、规范、含完整对角且系数有限，再按矩阵的维度和设备验证载荷。检查完成后仍可将同一CSR模式用于组合和消元。
     *
     * 该入口借用输入并在设备上做数值检查，不创建新的系统。它可用于验证刚完成的热组装模型，决定是否允许下游求解器读取。
     *
     * @throws std::invalid_argument 空间矩阵或载荷违背结构、设备或有限值约束。
     *
     * @param[in] spatial 非空方阵。
     * @param[in] load 等维向量。
     * @pre 当前设备global。
     * @note 无返回；形状、CSR或非有限值抛invalid_argument，CUDA异常传播。
     * @code{.cpp}
     * validateSystemValues(s, f);
     * @endcode
     */
    void validateSystemValues(const Matrix& spatial, const Vector<double>& load);
    class LinearSystem;
    namespace detail {
        class SystemAccess;
    }
    /**
     * @class emberfield::systems::LinearSystem
     * @brief 组合拥有最终矩阵与右端项，不混入求解器或初猜。
     * @details 工厂验证有限性和规范结构，输出global存储；复制独立拥有设备数据。
     * @code{.cpp}
     * solver.setup(system.matrix());
     * auto result = solver.apply(system.rhs(), x);
     * @endcode
     */
    class LinearSystem {
    public:
        /*!
         * @brief 矩阵，无参数无前提。
         * @return 生命周期内只读引用。
         * @code{.cpp}
         * auto& a = s.matrix();
         * @endcode
         */
        [[nodiscard]] const Matrix& matrix() const noexcept { return matrix_; }
        /*!
         * @brief 右端项，无参数无前提。
         * @return 生命周期内只读引用。
         * @code{.cpp}
         * auto& b = s.rhs();
         * @endcode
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
         * @code{.cpp}
         * LinearSystem s(std::move(a), std::move(b));
         * @endcode
         */
        LinearSystem(Matrix matrix, Vector<double> rhs) : matrix_(std::move(matrix)), rhs_(std::move(rhs)) {}
        Matrix matrix_; //!< 拥有矩阵及完整稀疏图。
        Vector<double> rhs_; //!< 拥有全维度右端项。
    };
    /*!
     * @brief 独立复制稳态方程。
     *
     * @details 采用完整空间矩阵和热载荷作为稳态离散方程，先验证 CSR 结构及载荷数值，再复制到独立拥有的系统对象。
     *
     * 入口保留原始矩阵与载荷，后续可据此恢复热反力与核算能量。规定温度由独立的 Dirichlet 消元入口处理。
     *
     * @throws std::invalid_argument 空间矩阵或载荷违背结构、设备或有限值约束。
     *
     * @param[in] spatial 空间项S。
     * @param[in] load 全载荷。
     * @pre 当前设备global，非空方阵，CSR行内排序唯一且每行有对角，输入有限。
     * @return A=S,b=f；参数错误invalid_argument，资源异常传播。
     * @code{.cpp}
     * auto s = buildSteadySystem(spatial, load);
     * @endcode
     */
    [[nodiscard]] LinearSystem buildSteadySystem(const Matrix& spatial, const Vector<double>& load);
    /*!
     * @brief 从空间、容量、外载荷和历史温度构造实际步长系统。
     *
     * @details
     * 验证空间和容量的规范模式以及向量尺寸、设备和有限性。按相同 CSR 槽组合 A=S+M/dt，同时使用 M/dt
     * 对已接受的历史向量做乘法并加当前载荷， 得到右端。
     *
     * 返回的是未施加本步规定温度的候选系统。固定步长及矩阵的重复场景可由 BackwardEulerPlan 复用准备状态。
     * @param[in] spatial 空间项。
     * @param[in] capacity 一致容量。
     * @param[in] load 载荷。
     * @param[in] previous 完整上一时刻场。
     * @param[in] timeStep 实际秒数。
     * @pre 同规范模式、设备与维数，输入有限，timeStep正有限。
     * @return 新拥有系统；非法参数invalid_argument，数值范围失败overflow_error，资源异常传播。
     *
     * @code{.cpp}
     * // previous 是已接受的温度，dt 是当前候选步的实际长度。
     * const auto system = buildBackwardEulerSystem(spatial, capacity, load, previous, dt);
     * const auto constrained = applyDirichlet(system, fixedDofs, fixedTemperatures);
     *
     * // x 与该系统同设备、同维数，调用者已准备初值。
     * solver.setup(constrained.matrix());
     * const auto result = solver.apply(constrained.rhs(), x);
     * if (result.status_ == emberfield::SolveStatus::Converged) {
     *     // 继续对当前候选做物理验收。
     * }
     * @endcode
     */
    [[nodiscard]] LinearSystem buildBackwardEulerSystem(const Matrix& spatial, const Matrix& capacity,
                                                        const Vector<double>& load, const Vector<double>& previous,
                                                        double timeStep);
    /*!
     * @brief 在保持 CSR 模式的前提下对线性系统施加规定温度。
     *
     * @details
     * 检查规定 DOF
     * 严格升序且均在系统范围，数值须有限。根据给定自由度和温度建立设备掩码与全长规定值，再执行列贡献转移、规定行替换及对应右端更新。
     *
     * 输出独立于输入，仍使用原有的结构槽。这样上层可重用模式并保留未消元输入用于残差或反力估算。
     * @param[in] system 未约束系统。
     * @param[in] dofs 严格递增的全局规定值编号。
     * @param[in] values 等长有限规定值。
     * @pre 编号合法，当前设备匹配。
     * @return 新系统；空约束为副本，全约束为单位阵；输入不变。
     * @throws std::invalid_argument 约束错误；数值失败overflow_error，资源异常传播。
     *
     * @code{.cpp}
     * auto constrained = applyDirichlet(system, fixedDofs, fixedTemperatures);
     * @endcode
     */
    [[nodiscard]] LinearSystem applyDirichlet(const LinearSystem& system, std::span<const std::uint64_t> dofs,
                                              std::span<const double> values);
} // namespace emberfield::systems
