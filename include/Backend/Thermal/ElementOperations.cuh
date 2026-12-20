/**
 * @file include/Backend/Thermal/ElementOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供体单元与边界侧的主机热积分。
 *
 * @details 入口借用已准备的物理求积表和逐点系数，返回独立持有条目的局部贡献，供后续装配。
 */

#pragma once
#include <Backend/FEM/Element/Integration.cuh>

/**
 * @namespace emberfield::thermal
 * @brief 提供局部热积分、GPU 批计算及热场后处理接口。
 */
namespace emberfield::thermal {
    namespace detail {
        class LocalResultAccess;
    }

    /**
     * @class emberfield::thermal::LocalMatrix
     * @brief 拥有一个单元或边界侧的主机局部矩阵。
     *
     * @details 方阵按行主序存储，条目 (a, b) 位于 a * size() + b。 结果由积分入口构造，可在积分表销毁后继续使用。
     * 外层装配使用产生该结果时对应的局部到全局映射。通过 entries()
     * 借出的引用依赖结果对象存活，跨作用域时可显式复制数据。
     */
    class LocalMatrix {
    public:
        /*! @brief 查询局部矩阵阶数。 @return 行数及列数。 */
        [[nodiscard]] std::size_t size() const noexcept { return size_; }

        /*! @brief 借用行主序矩阵条目。 @return 结果内部数组的只读引用。 */
        [[nodiscard]] const std::vector<double>& entries() const noexcept { return entries_; }

        /*!
         * @brief 查询局部矩阵条目。
         * @param[in] a 行。
         * @param[in] b 列。
         * @pre 无。
         * @return 数值；越界out_of_range。
         */
        [[nodiscard]] double operator()(std::size_t a, std::size_t b) const {
            if (a >= size_ || b >= size_) {
                throw std::out_of_range("局部矩阵索引越界");
            }
            return entries_[a * size_ + b];
        }

    private:
        friend class detail::LocalResultAccess;

        /*!
         * @brief 接管有效的行主序方阵。
         * @param[in] n 维数。
         * @param[in] v 数组。
         * @pre 仅内部工厂调用。
         * @note 无返回值。
         */
        LocalMatrix(std::size_t n, std::vector<double> v) : size_(n), entries_(std::move(v)) {}

        std::size_t size_; //!< 局部DOF数。
        std::vector<double> entries_; //!< 拥有的有限条目。
    };

    /**
     * @class emberfield::thermal::LocalVector
     * @brief 拥有一个单元或边界侧的主机局部向量。
     *
     * @details 每个局部自由度对应一个连续条目，按积分表的基函数或迹基函数顺序排列。
     * 结果由积分入口构造，可在积分表销毁后继续使用。 外层装配使用产生该结果时对应的局部到全局映射。通过 entries()
     * 借出的引用依赖结果对象存活，跨作用域时可显式复制数据。
     */
    class LocalVector {
    public:
        /*! @brief 查询局部自由度数。 @return 局部自由度数。 */
        [[nodiscard]] std::size_t size() const noexcept { return size_; }

        /*! @brief 借用连续存储的局部条目。 @return 结果内部数组的只读引用。 */
        [[nodiscard]] const std::vector<double>& entries() const noexcept { return entries_; }

        /*!
         * @brief 查询局部条目。
         * @param[in] a 局部行。
         * @pre 无。
         * @return 数值；越界out_of_range。
         */
        [[nodiscard]] double operator[](std::size_t a) const { return entries_.at(a); }

    private:
        friend class detail::LocalResultAccess;

        /*!
         * @brief 接管受检局部数据。
         * @param[in] n 维数。
         * @param[in] v 数组。
         * @pre 仅内部工厂调用。
         * @note 无返回值。
         */
        LocalVector(std::size_t n, std::vector<double> v) : size_(n), entries_(std::move(v)) {}

        std::size_t size_; //!< 局部DOF数。
        std::vector<double> entries_; //!< 拥有的有限条目。
    };

    /**
     * @class emberfield::thermal::ConvectionContribution
     * @brief 持有同一次侧积分生成的对流矩阵和环境载荷。
     *
     * @details 两项沿用相同的迹自由度顺序，并一起拥有局部存储。用矩阵更新空间系统，
     * 用载荷引入环境温度。在装配前借用两项时，保持本结果对象存活。
     *
     *
     * @par 使用示例
     * 调用方提供至少二次精确的侧积分表及按迹顺序排列的温度。
     * @code{.cpp}
     * #include <Backend/Thermal/ElementOperations.cuh>
     *
     * double convectionResidualAtFirstDof(const emberfield::fem::FacetIntegrationData& table,
     *     std::span<const double> temperature, double sectionScale) {
     *     std::vector<double> h(table.pointCount(), 9.0);
     *     std::vector<double> ambient(table.pointCount(), 295.0);
     *     const auto contribution = emberfield::thermal::integrateConvection(table, h, ambient, sectionScale);
     *     const auto& matrix = contribution.matrix();
     *     const auto& load = contribution.load();
     *     double residual = -load[0];
     *     for (std::size_t b = 0; b < matrix.size(); ++b) {
     *         residual += matrix(0, b) * temperature[b];
     *     }
     *     return residual;
     * }
     * @endcode
     */
    class ConvectionContribution {
    public:
        /*!
         * @brief 对流矩阵；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const LocalMatrix& matrix() const noexcept { return matrix_; }

        /*!
         * @brief 环境载荷；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const LocalVector& load() const noexcept { return load_; }

    private:
        friend class detail::LocalResultAccess;

        /*!
         * @brief 接管成对贡献。
         * @param[in] m 矩阵。
         * @param[in] v 向量。
         * @pre 同序同尺寸。
         * @note 无返回值。
         */
        ConvectionContribution(LocalMatrix m, LocalVector v) : matrix_(std::move(m)), load_(std::move(v)) {}

        LocalMatrix matrix_; //!< 迹矩阵W/K。
        LocalVector load_; //!< 环境载荷W。
    };

    /*!
     * @brief 计算导热刚度。
     *
     * @details 以物理梯度内积乘导热率及实际权重，累加上三角后镜像，保留局部基函数顺序。 Backend
     * 分配完整输出并借用积分表调用 Core，成功后返回拥有数据的结果。
     *
     * @par 权重、梯度与装配顺序
     * 令 w 为表中的物理权重乘截面尺度。对每个点，用该点的导热率乘 w，
     * 再与两个基函数的物理梯度点积相乘。各点的贡献累加到矩阵对应槽。
     * 二维物理权重来自面积测度，厚度只由 sectionScale 计入一次。
     * 返回方阵的 a、b 对应原积分表的局部自由度，可用同一局部到全局映射装配。
     * 即使系数有效，若刚度贡献全部消失，Core 也会报告数值下溢。
     *
     * @param[in] data 单元体积分表。
     * @param[in] conductivity 逐点正有限导热率，单位 W/(m·K)。
     * @param[in] sectionScale 二维正有限厚度，单位 m。三维取 1。
     * @pre 各样本与积分点一一对应并按原表顺序排列。
     * @return 对称局部矩阵，单位 W/K。
     * @throws std::invalid_argument 样本数、取值范围、截面尺度或求积精度不满足条件。
     * @throws fem::EvaluationError 局部数值在计算过程中不可表示。
     * @throws std::bad_alloc 分配局部结果失败。
     */
    [[nodiscard]] LocalMatrix integrateConductivity(const fem::CellIntegrationData& data,
                                                    std::span<const double> conductivity, double sectionScale);
    /*!
     * @brief 计算一致热容量。
     *
     * @details 以两基函数的乘积积分，生成一致容量矩阵。使用二次或更高精度规则。 Backend 分配完整输出并借用积分表调用
     * Core，成功后返回拥有数据的结果。
     *
     * @par 质量项与时间离散
     * 使用物理权重乘截面尺度，再乘该点体热容与两个基函数值。
     * 对角及非对角条目均保留，供后向 Euler 组合容量项及历史温度项。
     * 输入为已经合成的体热容，例如密度乘比热。若正容量的贡献全部消失，
     * 或计算过程出现不可表示的条目，则候选结果随异常清理。
     *
     * @param[in] data 单元体积分表。
     * @param[in] volumetricCapacity 逐点正有限体热容，单位 J/(m³·K)。
     * @param[in] sectionScale 二维正有限厚度，单位 m。三维取 1。
     * @pre 各样本与积分点一一对应并按原表顺序排列。
     * @return 对称局部矩阵，单位 J/K。
     * @throws std::invalid_argument 样本数、取值范围、截面尺度或求积精度不满足条件。
     * @throws fem::EvaluationError 局部数值在计算过程中不可表示。
     * @throws std::bad_alloc 分配局部结果失败。
     */
    [[nodiscard]] LocalMatrix integrateCapacity(const fem::CellIntegrationData& data,
                                                std::span<const double> volumetricCapacity, double sectionScale);
    /*!
     * @brief 计算体热源载荷。
     *
     * @details 以基函数加权积分。正热源增加方程右端，负热源减少右端。至少使用一次精确规则。 Backend
     * 分配完整输出并借用积分表调用 Core，成功后返回拥有数据的结果。
     *
     * @par 样本及局部编号
     * 每个自由度累加其基函数在各积分点的值与源密度、物理权重和截面尺度的乘积。
     * 常量源也应为每个积分点提供一项。结果是单元局部载荷，可沿单元自由度映射散射到全局右端。
     * 零系数或正负项抵消允许得到零载荷。
     *
     * @param[in] data 单元体积分表。
     * @param[in] source 逐点有符号体热源，单位 W/m³，须有限。
     * @param[in] sectionScale 二维正有限厚度，单位 m。三维取 1。
     * @pre 各样本与积分点一一对应并按原表顺序排列。
     * @return 局部右端，单位 W。
     * @throws std::invalid_argument 样本数、取值范围、截面尺度或求积精度不满足条件。
     * @throws fem::EvaluationError 局部数值在计算过程中不可表示。
     * @throws std::bad_alloc 分配局部结果失败。
     */
    [[nodiscard]] LocalVector integrateVolumeSource(const fem::CellIntegrationData& data,
                                                    std::span<const double> source, double sectionScale);
    /*!
     * @brief 计算规定向外热流的载荷。
     *
     * @details 按迹基函数积分并取负号。正外向热流减少方程右端。至少使用一次精确规则。 Backend
     * 分配完整输出并借用积分表调用 Core，成功后返回拥有数据的结果。
     *
     * @par 通量方向及侧测度
     * 输入应已按外法向定义。入口将每个样本乘迹基函数、物理权重和截面尺度后取负，
     * 因此负的外向热流表示流入，并增加右端。二维边权重乘厚度得到有效面积，
     * 三维侧权重直接提供面积测度。返回条目按侧表的迹自由度排列。
     *
     * @param[in] data 边界侧迹积分表。
     * @param[in] outwardFlux 逐点有符号外向热流密度，单位 W/m²，须有限。
     * @param[in] sectionScale 二维正有限厚度，单位 m。三维取 1。
     * @pre 各样本与积分点一一对应并按原表顺序排列。
     * @return 按迹自由度排列的局部右端，单位 W。
     * @throws std::invalid_argument 样本数、取值范围、截面尺度或求积精度不满足条件。
     * @throws fem::EvaluationError 局部数值在计算过程中不可表示。
     * @throws std::bad_alloc 分配局部结果失败。
     */
    [[nodiscard]] LocalVector integrateOutwardFlux(const fem::FacetIntegrationData& data,
                                                   std::span<const double> outwardFlux, double sectionScale);
    /*!
     * @brief 计算对流边界的矩阵和载荷。
     *
     * @details 用同一组权重、迹基函数与换热系数生成矩阵 H 和环境载荷 f。离散系统在左端累加 H，在右端累加
     * f。至少使用二次精确规则。 Backend 分配完整输出并借用积分表调用 Core，成功后返回拥有数据的结果。
     *
     * @par 离散贡献
     * 矩阵条目累加 w*h*N_a*N_b，环境载荷条目累加 w*h*T_ambient*N_a，
     * 其中 w 已乘截面尺度，N 为侧上的迹基函数。对于同序局部温度 T，
     * 两项共同给出外向对流项 H*T - f。若所有换热系数为零，两项均为零。
     * 当正对流的矩阵贡献在数值上全部消失，或任何乘加不可表示时，整对结果均不会返回。
     *
     * @param[in] data 边界侧迹积分表。
     * @param[in] coefficient 逐点非负有限换热系数，单位 W/(m²·K)。
     * @param[in] ambientTemperature 逐点非负有限环境温度，单位 K。
     * @param[in] sectionScale 二维正有限厚度，单位 m。三维取 1。
     * @pre 各样本与积分点一一对应并按原表顺序排列。
     * @return 同一迹顺序的成对结果。
     * @throws std::invalid_argument 样本数、取值范围、截面尺度或求积精度不满足条件。
     * @throws fem::EvaluationError 局部数值在计算过程中不可表示。
     * @throws std::bad_alloc 分配局部结果失败。
     */
    [[nodiscard]] ConvectionContribution integrateConvection(const fem::FacetIntegrationData& data,
                                                             std::span<const double> coefficient,
                                                             std::span<const double> ambientTemperature,
                                                             double sectionScale);
} // namespace emberfield::thermal
