/**
 * @file include/Backend/FEM/Element/Integration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为一阶体单元与活动外侧生成物理积分数据。
 *
 * @details
 * 体积分把参考点、求积权重及参考梯度映射到母单元。外侧积分保存物理点、正权重、迹基值和外法向。两个工厂持有输出数组，并通过共享空间保留局部编号的来源。
 */
#pragma once
#include <Backend/FEM/Element/Geometry.cuh>
#include <Core/DataStructure/FEM/Quadrature.cuh>
namespace emberfield::fem {
    class CellIntegrationData;
    class FacetIntegrationData;
    /*!
     * @brief 将参考单纯形求积规则映射到指定活动单元。
     *
     * @details
     * 按活动行取得几何和元型，选择该元型的参考规则并求形函数表。请求 0 或 1 使用一次规则，请求 2
     * 使用二次规则。将参考点用仿射变换映到物理坐标，将参考权重乘以 Jacobian 行列式绝对值，将参考梯度乘以逆 Jacobian
     * 的转置。基函数值与参考点的求值结果相同。
     *
     * @par 数据布局与精度
     * 位置、权重、基值和梯度采用共同的求积点顺序。梯度按点、局部自由度和物理分量平铺。二维权重以平方米计，三维权重以立方米计。表精度描述规则对多项式的精确次数，复杂材料或载荷的精度取决于被积函数。
     *
     * @par 选取求积规则
     *
     * 对仿射 P1
     * 单元，形函数的物理梯度在单元内为常量。导热系数为常量时，梯度内积用一次规则即可积分。两个形函数相乘为二次多项式，因此常量体热容的一致容量矩阵应选二次规则。一次规则在三角形和四面体上均有
     * 1 个点，二次规则分别有 3 个点和 4 个点。各物理权重之和在浮点误差范围内等于对应单元的面积或体积。
     *
     * @param[in] geometry 非空的活动域准备几何。
     * @param[in] cellRow 从零开始的活动行索引。
     * @param[in] degree 所需的参考规则精度，允许 0、1 或 2。
     * @return 拥有物理数组及空间所有权的积分表。
     * @throws std::invalid_argument 几何为空或求积精度不受支持。
     * @throws std::out_of_range 活动行索引越界。
     * @throws std::length_error 积分表长度乘法溢出。
     * @throws std::logic_error 参考基表违反尺寸约定。
     * @throws EvaluationError 物理点、梯度或正权重无法表示。
     * @see CellIntegrationData
     */
    [[nodiscard]] CellIntegrationData evaluateCellIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                              std::size_t cellRow, unsigned degree = 2);
    /*!
     * @brief 为准备拓扑中的活动域外侧生成物理求积表。
     *
     * @details
     * 通过拓扑侧索引取得外侧几何。二维母单元采用线段规则，三维母单元采用三角形规则，请求 0 或 1 选择一次规则，2
     * 选择二次规则。用参考迹基值对有序侧顶点插值求物理点，按侧 Jacobian
     * 缩放参考权重。每个求积点重复保存相同的仿射侧外法向。
     *
     * @par 母单元和迹的对应
     * 通过母单元引用定位活动行。输出把迹基函数的顺序和母单元局部编号一起保存，可直接建立全局散入表。侧权重表示长度或面积，二维模型的厚度由上层热积分应用。
     *
     * @par 侧权重与符号
     *
     * 参考线段的权重和为 1，参考三角形为
     * 1/2。分别乘以边长和二倍三角形面积后，物理权重之和等于对应物理侧的测度，允许浮点舍入误差。每点权重为正，外向信息通过单位法向表达。热流散入对载荷采用的正负号由热算子决定。常量对流系数乘两个迹基值形成二次项，构造对流矩阵时可选二次规则。
     *
     * @param[in] geometry 非空的活动域准备几何。
     * @param[in] facetIndex 从零开始的拓扑侧索引，对应唯一母单元的外侧。
     * @param[in] degree 所需的参考规则精度，允许 0、1 或 2。
     * @return 拥有积分点、权重、迹基值、外法向和来源空间的侧表。
     * @throws std::invalid_argument 几何为空、索引对应内部侧或求积精度不受支持。
     * @throws std::out_of_range 拓扑侧索引越界。
     * @throws std::length_error 积分表长度乘法溢出。
     * @throws std::logic_error 外侧母单元违反空间关联约定。
     * @throws EvaluationError 侧坐标或正权重无法表示。
     * @see FacetIntegrationData
     */
    [[nodiscard]] FacetIntegrationData evaluateFacetIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                                std::size_t facetIndex, unsigned degree = 2);
    /**
     * @class emberfield::fem::CellIntegrationData
     * @brief 持有物理体单元的点、权重、基值与梯度。
     *
     * @details
     * 设求积点数为 Q、局部自由度数为 N、母单元维数为 D。points() 与 physicalWeights() 长度为 Q。第 q 点的第 a
     * 个形函数值位于 q × N + a，物理梯度的第 i 个分量位于 (q × N + a) × D + i。局部列与 space()->cellDofs(cellRow())
     * 同序。二维点使用零 z 分量，梯度仅含 x、y 分量。物理梯度单位为每米。
     *
     * @par 所有权与复用
     * 各数组由表持有，表共享有限元空间。准备几何离开作用域后，这些数组和局部编号仍有效。同一个表可与不同材料或源样本组合，或和其他同形体积分表一同上传。
     *
     * @par 局部行的读法
     *
     * 例如二次规则的三角形有 3 个点、3 个局部自由度和 2 个物理方向。基值数组有 9 个数，梯度数组有 18 个数。读取第 2
     * 个点、第 1 个局部自由度的 y 向梯度时，按零基索引取 gradients()[7]，其中 7 = (1 × 3 + 0) × 2 + 1。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * double integrateLocalBasis(std::shared_ptr<const emberfield::fem::PreparedGeometry> geometry,
     *                            std::size_t cellRow) {
     *     const auto table = emberfield::fem::evaluateCellIntegration(geometry, cellRow);
     *     const auto localCount = table.dofCount();
     *     double integral = 0.0;
     *     for (std::size_t point = 0; point < table.pointCount(); ++point) {
     *         integral += table.physicalWeights()[point] * table.values()[point * localCount];
     *     }
     *     return integral;
     * }
     * @endcode
     */
    class CellIntegrationData {
    public:
        /*!
         * @brief 查询积分表的编号来源。
         * @return 原空间的共享指针引用。
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 查询积分表对应的母单元行。
         * @return 空间中的零基活动行。
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }

        /*!
         * @brief 查询表中梯度分量数。
         * @return 母单元维数。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 查询实际选中规则的精度。
         * @return 参考规则保证精确的最高多项式次数。
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 查询物理求积点。
         * @return 按求积点序排列的米制三分量坐标引用。
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& points() const noexcept { return points_; }

        /*!
         * @brief 查询缩放后的求积权重。
         * @return 已包含体 Jacobian 行列式绝对值的正权重引用。
         */
        [[nodiscard]] const std::vector<double>& physicalWeights() const noexcept { return physicalWeights_; }

        /*!
         * @brief 查询求积点的形函数值。
         * @return 按点和局部自由度平铺的数组引用。
         */
        [[nodiscard]] const std::vector<double>& values() const noexcept { return values_; }

        /*!
         * @brief 查询形函数的物理梯度。
         * @return 按点、局部自由度和物理方向平铺的每米梯度引用。
         */
        [[nodiscard]] const std::vector<double>& gradients() const noexcept { return gradients_; }

        /*!
         * @brief 查询所选规则的点数。
         * @return 位置及权重数组的共同长度。
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_.size(); }

        /*!
         * @brief 查询体单元积分表的局部宽度。
         * @return 该活动行的母单元自由度数。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return space_->cellDofs(cellRow_).size(); }

    private:
        CellIntegrationData() = default; //!< 仅积分工厂构造成功候选。
        friend CellIntegrationData evaluateCellIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                           std::size_t cellRow,
                                                           unsigned degree);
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
     * @brief 持有活动域外侧的物理积分表及母单元迹编号。
     *
     * @details
     * facetIndex() 与 geometry->topology() 的侧编号一致，cellRow() 是母单元的活动行。若迹宽为 N，第 q 个积分点的第 a
     * 个基值位于 q × N + a。parentLocalDofs()[a]
     * 指向母单元本地编号，再由该行空间映射取得全局编号。积分点、权重和法向数组均按同一求积点顺序排列。
     *
     * @par 单位与所有权
     * 二维法向在 XY
     * 平面内，侧权重以米计。三维侧权重以平方米计。数组由表持有，空间由共享指针保留，可在释放准备几何后使用。热流或对流计算可以在同一侧表上替换取样值。
     *
     * @par 迹向量和矩阵
     *
     * 三维三角侧的每个求积点有三个迹基值。局部向量以迹编号为下标，局部方阵的行和列都使用这套编号。设侧局部自由度 a
     * 映射到母单元局部编号 i，则它的全局目标是母单元活动行中下标 i
     * 对应的自由度。拓扑节点键的排序用于匹配侧身份，数值散入沿母单元参考侧的顺序。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::vector<emberfield::fem::DofIndex> exteriorTraceDofs(
     *     std::shared_ptr<const emberfield::fem::PreparedGeometry> geometry,
     *     std::size_t facetIndex) {
     *     const auto table = emberfield::fem::evaluateFacetIntegration(geometry, facetIndex);
     *     const auto parentDofs = table.space()->cellDofs(table.cellRow());
     *     std::vector<emberfield::fem::DofIndex> result;
     *     result.reserve(table.dofCount());
     *     for (const auto localDof : table.parentLocalDofs()) {
     *         result.push_back(parentDofs[localDof]);
     *     }
     *     return result;
     * }
     * @endcode
     */
    class FacetIntegrationData {
    public:
        /*!
         * @brief 查询迹编号所用的有限元空间。
         * @return 原空间的共享指针引用。
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 查询侧的母单元活动行。
         * @return 空间中的零基行号。
         */
        [[nodiscard]] std::size_t cellRow() const noexcept { return cellRow_; }

        /*!
         * @brief 查询来源侧在准备拓扑中的位置。
         * @return 零基拓扑侧索引。
         */
        [[nodiscard]] std::size_t facetIndex() const noexcept { return facetIndex_; }

        /*!
         * @brief 查询侧的母单元身份。
         * @return 原网格母单元引用及其局部侧号。
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 查询迹到母单元局部自由度的映射。
         * @return 与迹基值列同序的母单元局部编号引用。
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 查询侧的母单元维数。
         * @return 二维线段侧返回 2，三维三角侧返回 3。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 查询实际侧求积规则的精度。
         * @return 参考规则保证精确的最高多项式次数。
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 查询侧上的物理求积点。
         * @return 按求积序排列的米制三分量坐标引用。
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& points() const noexcept { return points_; }

        /*!
         * @brief 查询包含侧测度的求积权重。
         * @return 二维为米、三维为平方米的正权重引用。
         */
        [[nodiscard]] const std::vector<double>& physicalWeights() const noexcept { return physicalWeights_; }

        /*!
         * @brief 查询侧上的迹基值。
         * @return 按点和迹自由度平铺的数组引用。
         */
        [[nodiscard]] const std::vector<double>& traceValues() const noexcept { return traceValues_; }

        /*!
         * @brief 查询各求积点的单位外法向。
         * @return 沿点序重复保存该仿射侧外法向的数组引用。
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& normals() const noexcept { return normals_; }

        /*!
         * @brief 查询侧规则的点数。
         * @return 位置、权重和法向的共同长度。
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_.size(); }

        /*!
         * @brief 查询侧积分的局部宽度。
         * @return 该侧的迹自由度数。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return parentLocalDofs_.size(); }

    private:
        FacetIntegrationData() = default; //!< 仅积分工厂构造成功候选。
        friend FacetIntegrationData evaluateFacetIntegration(std::shared_ptr<const PreparedGeometry> geometry,
                                                             std::size_t facetIndex,
                                                             unsigned degree);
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
