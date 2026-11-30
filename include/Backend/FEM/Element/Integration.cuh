/**
 * @file include/Backend/FEM/Element/Integration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备单元与侧积分点的物理数据表。
 *
 * @details
 * 积分入口选择参考单纯形的求积规则，再按仿射几何把参考点、权重和基函数梯度转换为物理量。侧积分以母元迹自由度顺序排列，保留与共享几何的来源关系。
 *
 * 结果表拥有生成的积分数据，并借助共享对象保持来源有效。热积分可复用表计算不同系数或直接上传设备批次。
 */
#pragma once
#include <Backend/FEM/Element/Geometry.cuh>
#include <Core/DataStructure/FEM/Quadrature.cuh>
namespace emberfield::fem {
    class CellIntegrationData;
    class FacetIntegrationData;
    /*!
     * @brief 将参考求积点、基值及梯度映射到指定物理单元。
     *
     * @details
     * 根据精度选择参考求积规则，再应用母元仿射变换得到物理点、测度权重和物理基函数梯度。基值按求积点再按母元局部自由度排列，梯度在其后增加物理分量维。
     *
     * 结果拥有积分数组，并保留对空间的共享引用。调用者可以复用这一表计算数种材料系数，或者把等形的多个表上传设备。
     * @param[in] geometry 已准备几何。
     * @param[in] cellRow 活动行。
     * @param[in] degree 请求精度0..2。
     * @pre geometry非空。
     * @return 拥有数组的表。
     * @throws std::invalid_argument 非法请求；out_of_range越界；EvaluationError数值失败。
     *
     * @code{.cpp}
     * const auto table = evaluateCellIntegration(geometry, row, 2);
     * @endcode
     */
    [[nodiscard]] CellIntegrationData evaluateCellIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                              std::size_t cellRow, unsigned degree = 2);
    /*!
     * @brief 生成活动域外侧的物理求积和迹基值。
     *
     * @details
     * 先验证侧在准备拓扑中是外侧，依据母元局部侧选择参考求积规则。映射后保存米制坐标、侧权重、外法向及按迹编号排列的基值。
     *
     * 调用者用母元局部编号表把迹向量解释为全局组装模板。内部侧、无效行或几何/积分失败按各自错误位置报告。
     * @param[in] geometry 已准备几何。
     * @param[in] facetIndex 拓扑侧行。
     * @param[in] degree 请求精度0..2。
     * @pre geometry非空。
     * @return 拥有数组的迹表；内部侧invalid_argument，越界out_of_range，数值失败EvaluationError。
     *
     * @code{.cpp}
     * const auto side = evaluateFacetIntegration(geometry, facetIndex, 2);
     * @endcode
     */
    [[nodiscard]] FacetIntegrationData evaluateFacetIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                                std::size_t facetIndex, unsigned degree = 2);
    /**
     * @class emberfield::fem::CellIntegrationData
     * @brief 拥有一个体单元的物理积分表。
     *
     * @details
     * 第 q 个求积点对应第 q
     * 个物理权重，并配有按母元局部编号排列的基值和物理梯度。梯度数组的最内层是物理坐标分量，读取时使用 dimension 与
     * dofCount 确定跨度。
     *
     * 空间共享引用使母元、参考键和编号在表活跃期间有效。外部积分以此表为输入，可按不同材料、热源或截面重复计算。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto table = evaluateCellIntegration(geometry, cellRow, 2);
     * auto k = thermal::integrateConductivity(table, conductivitySamples, sectionScale);
     * @endcode
     */
    class CellIntegrationData {
    public:
        /*!
         * @brief 空间来源；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.space();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 母单元空间行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.cellRow();
         * @endcode
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }

        /*!
         * @brief 母单元维数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dimension();
         * @endcode
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 真实规则精度；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.exactDegree();
         * @endcode
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 米制实际积分点；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.points();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& points() const noexcept { return points_; }

        /*!
         * @brief 含实际测度的正权重；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.physicalWeights();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& physicalWeights() const noexcept { return physicalWeights_; }

        /*!
         * @brief 逐点局部基值；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.values();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& values() const noexcept { return values_; }

        /*!
         * @brief 逐点实际梯度；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.gradients();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& gradients() const noexcept { return gradients_; }

        /*!
         * @brief 积分点数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.pointCount();
         * @endcode
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_.size(); }

        /*!
         * @brief 局部自由度数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return space_->cellDofs(cellRow_).size(); }

    private:
        CellIntegrationData() = default; //!< 仅积分工厂构造成功候选。
        friend CellIntegrationData evaluateCellIntegration(std::shared_ptr<const PreparedGeometry>, std::size_t,
                                                           unsigned);
        std::shared_ptr<const FiniteElementSpace> space_; //!< 空间生命周期。
        std::size_t cellRow_{}; //!< 母单元行。
        unsigned dimension_{}; //!< 母元维数。
        unsigned exactDegree_{}; //!< 实际规则精度。
        std::vector<std::array<double, 3>> points_; //!< 实际点坐标。
        std::vector<double> physicalWeights_; //!< 不含厚度的权重。
        std::vector<double> values_; //!< q*n+a的基值。
        std::vector<double> gradients_; //!< (q*n+a)*d+k实际梯度。
    };
    /**
     * @class emberfield::fem::FacetIntegrationData
     * @brief 拥有一个活动外侧的物理求积表和迹编号。
     *
     * @details
     * 物理权重已经包含侧 Jacobian。迹基值按侧自由度序排列，parentLocalDofs_
     * 给出每个侧局部编号在母元中的位置；法向按母元外向选择。
     *
     * 表拥有求值数组，并借助共享空间保留几何来源。对流的局部矩阵、环境温度载荷和外向通量都依赖同一迹顺序。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto table = evaluateFacetIntegration(geometry, facetIndex, 2);
     * auto load = thermal::integrateOutwardFlux(table, fluxSamples, sectionScale);
     * @endcode
     */
    class FacetIntegrationData {
    public:
        /*!
         * @brief 空间来源；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.space();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 母单元空间行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.cellRow();
         * @endcode
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }

        /*!
         * @brief 拓扑侧行；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.facetIndex();
         * @endcode
         */
        [[nodiscard]] std::size_t facetIndex() const noexcept { return facetIndex_; }

        /*!
         * @brief 母单元侧；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.use();
         * @endcode
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 迹到母局部；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.parentLocalDofs();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 母单元维数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dimension();
         * @endcode
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 真实规则精度；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.exactDegree();
         * @endcode
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 米制实际积分点；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.points();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& points() const noexcept { return points_; }

        /*!
         * @brief 含实际测度的正权重；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.physicalWeights();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& physicalWeights() const noexcept { return physicalWeights_; }

        /*!
         * @brief 逐点局部基值；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.traceValues();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& traceValues() const noexcept { return traceValues_; }

        /*!
         * @brief 单位外法向；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.normals();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& normals() const noexcept { return normals_; }

        /*!
         * @brief 积分点数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.pointCount();
         * @endcode
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_.size(); }

        /*!
         * @brief 局部自由度数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return parentLocalDofs_.size(); }

    private:
        FacetIntegrationData() = default; //!< 仅积分工厂构造成功候选。
        friend FacetIntegrationData evaluateFacetIntegration(std::shared_ptr<const PreparedGeometry>, std::size_t,
                                                             unsigned);
        std::shared_ptr<const FiniteElementSpace> space_; //!< 空间生命周期。
        std::size_t cellRow_{}; //!< 母单元行。
        std::size_t facetIndex_{}; //!< 侧行。
        mesh::FacetUse use_; //!< 母侧。
        std::vector<std::size_t> parentLocalDofs_; //!< 迹到母局部顺序。
        unsigned dimension_{}; //!< 母元维数。
        unsigned exactDegree_{}; //!< 实际规则精度。
        std::vector<std::array<double, 3>> points_; //!< 实际点坐标。
        std::vector<double> physicalWeights_; //!< 不含厚度的权重。
        std::vector<double> traceValues_; //!< q*nf+a的迹值。
        std::vector<std::array<double, 3>> normals_; //!< 每点外法向。
    };
} // namespace emberfield::fem
