/**
 * @file include/Backend/Thermal/ElementOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 CPU 单元导热、容量、热源及自然侧积分。
 *
 * @details Backend 验证积分表、采样系数和截面因子，分配局部矩阵或向量后将计算交给
 * Core。对流贡献以配对方式返回局部矩阵和环境温度载荷。
 *
 * 局部结果保留积分表的行列约定，供全局组装映射使用。结果数据独立拥有，积分表可继续用于别的系数。
 */
/**
 * @namespace emberfield::thermal::detail
 * @brief 后处理专用的有界设备执行组件，不改变独立主机适配接口。
 */

#pragma once
#include <Backend/FEM/Element/Integration.cuh>

namespace emberfield::thermal {
    namespace detail {
        class LocalResultAccess;
    }
    /**
     * @class emberfield::thermal::LocalMatrix
     * @brief 局部方阵拥有值，不携带全局索引或设备资源。
     * @code{.cpp}
     * auto result = integrateConductivity(data, samples, scale);
     * @endcode
     */
    class LocalMatrix {
    public:
        /*!
         * @brief 局部DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return size_; }
        /*!
         * @brief 局部行主序数组；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.entries();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& entries() const noexcept { return entries_; }
        /*!
         * @brief 查询局部矩阵条目。
         * @param[in] a 行。
         * @param[in] b 列。
         * @pre 无。
         * @return 数值；越界out_of_range。
         * @code{.cpp}
         * auto x = m(0, 1);
         * @endcode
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
         * @brief 接管受检局部数据。
         * @param[in] n 维数。
         * @param[in] v 数组。
         * @pre 仅内部工厂调用。
         * @note 无返回值。
         * @code{.cpp}
         * LocalMatrix x(n, std::move(v));
         * @endcode
         */
        LocalMatrix(std::size_t n, std::vector<double> v) : size_(n), entries_(std::move(v)) {}
        std::size_t size_; //!< 局部DOF数。
        std::vector<double> entries_; //!< 拥有的有限条目。
    };
    /**
     * @class emberfield::thermal::LocalVector
     * @brief 局部载荷拥有值，不携带全局索引或设备资源。
     * @code{.cpp}
     * auto result = integrateVolumeSource(data, samples, scale);
     * @endcode
     */
    class LocalVector {
    public:
        /*!
         * @brief 局部DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return size_; }
        /*!
         * @brief 局部行主序数组；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.entries();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& entries() const noexcept { return entries_; }
        /*!
         * @brief 查询局部条目。
         * @param[in] a 局部行。
         * @pre 无。
         * @return 数值；越界out_of_range。
         * @code{.cpp}
         * auto x = v[0];
         * @endcode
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
         * @code{.cpp}
         * LocalVector x(n, std::move(v));
         * @endcode
         */
        LocalVector(std::size_t n, std::vector<double> v) : size_(n), entries_(std::move(v)) {}
        std::size_t size_; //!< 局部DOF数。
        std::vector<double> entries_; //!< 拥有的有限条目。
    };
    /**
     * @class emberfield::thermal::ConvectionContribution
     * @brief 同一侧对流矩阵和载荷的组合，不丢弃环境温度项。
     * @code{.cpp}
     * auto c = integrateConvection(data, h, ambient, scale);
     * @endcode
     */
    class ConvectionContribution {
    public:
        /*!
         * @brief 对流矩阵；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.matrix();
         * @endcode
         */
        [[nodiscard]] const LocalMatrix& matrix() const noexcept { return matrix_; }
        /*!
         * @brief 环境载荷；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.load();
         * @endcode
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
         * @code{.cpp}
         * ConvectionContribution c(std::move(m), std::move(v));
         * @endcode
         */
        ConvectionContribution(LocalMatrix m, LocalVector v) : matrix_(std::move(m)), load_(std::move(v)) {}
        LocalMatrix matrix_; //!< 迹矩阵W/K。
        LocalVector load_; //!< 环境载荷W。
    };
    /*!
     * @brief 积分导热刚度。
     *
     * @details
     * 在每个积分点计算两个物理基函数梯度的点积，乘以相应导热系数、物理积分权重和截面尺度。所有积分点的贡献累加到同一局部条目，给出各向同性导热的单元刚度矩阵。
     *
     * 矩阵按积分表的局部基函数次序保存，后续组装应用同一单元的自由度映射。常系数也必须按积分点数重复填充样本。
     *
     * @throws fem::EvaluationError 局部矩阵条目不可表示。
     *
     * @param[in] data 体表。
     * @param[in] conductivity 按点的正有限k。
     * @param[in] sectionScale 二维厚度或三维1。
     * @pre 样本数等于点数，来源同表。
     * @return 局部K，W/K；非法参数invalid_argument，数值失败EvaluationError。
     * @code{.cpp}
     * auto k = integrateConductivity(t, kSamples, 0.01);
     * @endcode
     */
    [[nodiscard]] LocalMatrix integrateConductivity(const fem::CellIntegrationData& data,
                                                    std::span<const double> conductivity, double sectionScale);
    /*!
     * @brief 积分一致容量。
     *
     * @details
     * 用二次精确规则积分体积热容与两个基函数值的乘积，保留不同局部基函数间的耦合项。物理积分权重与截面尺度共同决定本单元的体积分贡献。
     *
     * 输出是用于瞬态热分析的一致热容量矩阵。将它与相同自由度布局上的导热矩阵和前态温度一起交给时间离散入口。材料样本须与积分点按相同次序一一对应。
     *
     * @throws fem::EvaluationError 局部容量矩阵条目不可表示。
     *
     * @param[in] data 二次精确体表。
     * @param[in] volumetricCapacity 按点的正有限cV。
     * @param[in] sectionScale 二维厚度或三维1。
     * @pre 样本数等于点数。
     * @return 局部M，J/K，不是M/dt；非法参数invalid_argument，数值失败EvaluationError。
     * @code{.cpp}
     * auto m = integrateCapacity(t, cSamples, 0.01);
     * @endcode
     */
    [[nodiscard]] LocalMatrix integrateCapacity(const fem::CellIntegrationData& data,
                                                std::span<const double> volumetricCapacity, double sectionScale);
    /*!
     * @brief 积分体源载荷。
     *
     * @details
     * 把每个积分点上的体积热源乘以局部基函数值、物理积分权重和截面尺度，再对各积分点求和。源项允许带符号，正值向系统添加热量。
     *
     * 返回局部自由度顺序上的右端向量。若同一单元叠加多个体源，调用者可以先合成该单元的样本，或在一致的局部自由度映射下累加结果。
     *
     * @throws fem::EvaluationError 局部源项载荷不可表示。
     *
     * @param[in] data 体表。
     * @param[in] source 按点的有限有符号Q。
     * @param[in] sectionScale 二维厚度或三维1。
     * @pre 样本数相等且规则至少一次精确。
     * @return 局部f，W；非法参数invalid_argument，数值失败EvaluationError。
     * @code{.cpp}
     * auto f = integrateVolumeSource(t, qSamples, 0.01);
     * @endcode
     */
    [[nodiscard]] LocalVector integrateVolumeSource(const fem::CellIntegrationData& data,
                                                    std::span<const double> source, double sectionScale);
    /*!
     * @brief 积分向外通量的负载荷。
     *
     * @details
     * 在侧的积分点上，用迹基函数和物理边界测度积分给定的向外热流，并乘以截面尺度。以正向外为约定，正通量在系统右端产生负载荷。
     *
     * 输出按侧迹基函数次序排列。将结果散布至母单元时，需要采用同一侧的有序迹自由度映射。
     *
     * @throws fem::EvaluationError 局部通量载荷不可表示。
     *
     * @param[in] data 侧表。
     * @param[in] outwardFlux 按点的q·n，正值向外。
     * @param[in] sectionScale 二维厚度或三维1。
     * @pre 样本数相等且规则至少一次精确。
     * @return 迹载荷，W；非法参数invalid_argument，数值失败EvaluationError。
     * @code{.cpp}
     * auto f = integrateOutwardFlux(t, gSamples, 0.01);
     * @endcode
     */
    [[nodiscard]] LocalVector integrateOutwardFlux(const fem::FacetIntegrationData& data,
                                                   std::span<const double> outwardFlux, double sectionScale);
    /*!
     * @brief 成对积分对流项。
     *
     * @details
     * 同一次侧积分生成两项贡献。对流系数乘迹基函数乘积给出左端边界矩阵，对流系数乘环境温度和迹基函数给出右端载荷。两项使用同一组物理权重及截面尺度。
     *
     * 将矩阵与载荷分别组装到空间矩阵及右端。二者来自同一侧并共用迹自由度次序，积分规则须能处理二次基函数乘积。
     *
     * @throws fem::EvaluationError 对流矩阵或载荷条目不可表示。
     *
     * @param[in] data 二次精确侧表。
     * @param[in] coefficient 按点的有限h>=0。
     * @param[in] ambientTemperature 按点的有限K值>=0。
     * @param[in] sectionScale 二维厚度或三维1。
     * @pre 样本数与点数相等且同表采样。
     * @return H及f∞；非法参数invalid_argument，数值失败EvaluationError。
     * @code{.cpp}
     * auto c = integrateConvection(t, hSamples, ambientSamples, 0.01);
     * @endcode
     */
    [[nodiscard]] ConvectionContribution integrateConvection(const fem::FacetIntegrationData& data,
                                                             std::span<const double> coefficient,
                                                             std::span<const double> ambientTemperature,
                                                             double sectionScale);
} // namespace emberfield::thermal
