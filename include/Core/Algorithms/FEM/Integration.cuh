/**
 * @file include/Core/Algorithms/FEM/Integration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从参考求积规则生成物理积分表。
 *
 * @details
 * 通过仿射映射将参考点转换到物理坐标，按测度缩放权重并按逆变换映射基函数梯度。体表和侧表借用显式布局和可写数组，由 FEM
 * 封装保存来源。
 */
#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <array>
#include <span>

namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::AffineMapView
     * @brief 借用同一单元的仿射映射数据。
     *
     * @details dimension 为 d 时，Jacobian 与逆矩阵按行主序各读取 d² 项。
     * vertices_[0] 提供仿射原点，determinant_ 保存 Jacobian 行列式绝对值，供正权缩放。
     * 各数组须来自同一次几何计算，并在借用期间保持有效。
     * @see emberfield::algorithms::fem::mapCellIntegration
     */
    struct AffineMapView {
        mesh::CellRef cell_; //!< 母单元身份。
        std::span<const std::array<double, 3>> vertices_; //!< 原序顶点。
        std::span<const double> jacobian_, //!< 行主序 Jacobian。
            inverse_; //!< 行主序逆 Jacobian。
        double determinant_; //!< 绝对物理行列式。
    };

    /**
     * @struct emberfield::algorithms::fem::PhysicalIntegrationOutput
     * @brief 借用物理积分结果的三个可写宿主数组。
     *
     * @details 对 Q 个积分点，坐标与权重数组各有 Q 项。第三个数组在体积分中按
     * 积分点、局部基函数和物理方向存储梯度，在侧积分中按积分点和侧顶点存储迹值。
     * 二维只写坐标的前两个分量，若需要完整的三维坐标表示，调用方应先把第三分量置零。
     * 异常退出时各数组可能只填充了一部分。
     *
     * @see emberfield::algorithms::fem::mapCellIntegration
     * @see emberfield::algorithms::fem::mapFacetIntegration
     *
     * @par 使用示例
     * 下例对米制三角形 (0,0)、(2,0)、(0,1) 使用单点参考求积。基函数梯度先在参考域求值，
     * 然后与同一规则的点和权重一起映射到物理单元。
     * @code{.cpp}
     * const emberfield::fem::ElementKey key{emberfield::mesh::CellFamily::Triangle};
     * const std::array<std::array<double, 3>, 3> vertices{{{0, 0, 0}, {2, 0, 0}, {0, 1, 0}}};
     * const std::array<double, 4> jacobian{2, 0, 0, 1};
     * const std::array<double, 4> inverse{0.5, 0, 0, 1};
     * const AffineMapView geometry{{0, 0}, vertices, jacobian, inverse, 2};
     * const std::array<std::array<double, 3>, 1> referencePoints{{{1.0 / 3, 1.0 / 3, 0}}};
     * const std::array<double, 1> referenceWeights{0.5};
     * std::array<double, 3> basis{};
     * std::array<double, 6> referenceGradients{};
     * evaluateBasis(key, referencePoints, basis, referenceGradients);
     *
     * std::array<std::array<double, 3>, 1> points{};
     * std::array<double, 1> weights{};
     * std::array<double, 6> gradients{};
     * PhysicalIntegrationOutput output{points, weights, gradients};
     * mapCellIntegration(2, 3, geometry, referencePoints, referenceWeights, referenceGradients, output);
     * // 物理点为 (2/3,1/3,0)，物理权重为 1，第二个基函数的梯度为 (0.5,0)。
     * @endcode
     */
    struct PhysicalIntegrationOutput {
        std::span<std::array<double, 3>> points_; //!< 输出物理坐标。
        std::span<double> physicalWeights_; //!< 各积分点的正物理权重。
        std::span<double> gradients_; //!< 展平的体梯度分量或侧迹值。
    };

    /*!
     * @brief 将参考体积分点、权重和基函数梯度映射到物理单元。
     *
     * @details 对每个参考点，使用 x = x0 + Jξ 计算米制坐标，并以 |det J| 乘参考权重。
     * 设参考梯度为列向量，物理梯度为其左乘 J 的逆转置。计算按点写入坐标和权重，
     * 随后按局部基编号填充梯度。梯度下标为 (q*dofs+a)*dimension+i。
     *
     * @par 数值与数组边界
     * 坐标、权重和梯度用 long double 中间量累加或相乘，再转换为 double 并检查。
     * 参考权重已包含参考单纯形的测度，所以此处乘行列式绝对值。梯度以 m⁻¹ 表示，
     * 权重单位按空间维数为 m² 或 m³。在固定 d 下，每点的主要计算量随 dofs 线性增长。
     * 调用方持有输出，二维坐标的第三分量保留原值。
     *
     * @param[in] dimension 空间维数，取 2 或 3。
     * @param[in] dofs 每个积分点的局部基函数数。
     * @param[in] geometry 本单元的原点、Jacobian、逆矩阵和行列式绝对值。
     * @param[in] referencePoints Q 个参考坐标。
     * @param[in] referenceWeights 与参考点同序的 Q 个正权。
     * @param[in] referenceGradients Q*dofs*dimension 个参考梯度分量。
     * @param[out] output 长度依次为 Q、Q、Q*dofs*dimension 的可写数组。
     * @pre 几何和求积数据已验证，输入、输出的顺序及形状相符，输出数组不相互交叠或覆盖输入。
     * @throws emberfield::fem::EvaluationError 坐标或梯度转换为非有限值，或物理权重转换后非有限或非正。
     * @note 异常携带单元及积分点位置，已写入的结果可能不完整。
     * @see emberfield::algorithms::fem::evaluateBasis
     *
     * @code{.cpp}
     * // geometry 来自同一单元。参考点、权重及梯度已按同一规则准备。
     * PhysicalIntegrationOutput output{points, weights, gradients};
     * mapCellIntegration(2, 3, geometry, referencePoints, referenceWeights, referenceGradients, output);
     * const auto firstWeightM2 = weights.front();
     * @endcode
     */
    void mapCellIntegration(unsigned dimension, std::size_t dofs, AffineMapView geometry,
                            std::span<const std::array<double, 3>> referencePoints,
                            std::span<const double> referenceWeights, std::span<const double> referenceGradients,
                            PhysicalIntegrationOutput output);
    /*!
     * @brief 将参考侧求积映射为物理点、侧权重和一阶迹基值。
     *
     * @details 在线段上用 (1-u,u)，在三角形侧上用 (1-u-v,u,v) 作为侧顶点的权重。
     * 按相同顺序组合米制顶点生成物理坐标，并把这些权重写入 gradients_ 槽作为迹值。
     * 侧积分权重等于参考权重乘侧 Jacobian。在线段上 Jacobian 等于长度，在三角形侧上等于两倍面积。
     *
     * @par 写入顺序
     * 每点先写迹值，再写有效维度的坐标，最后写入正的物理权重。
     * 因此坐标或权重检查失败时，该点的迹值可能已写入。二维自然边界积分需要的截面厚度
     * 由后续热积分使用。调用方可以用同一迹顺序将局部值对应回母单元自由度。
     *
     * @param[in] dimension 母单元空间维数，取 2 或 3。
     * @param[in] use 用于报告错误的母元与局部侧身份。
     * @param[in] vertices 有序侧顶点，二维为两项，三维为三项。
     * @param[in] surfaceJacobian 已验证的有限正侧 Jacobian。
     * @param[in] referencePoints Q 个有效参考侧坐标，线段使用首分量，三角形使用前两分量。
     * @param[in] referenceWeights 与参考点同序的 Q 个正权。
     * @param[out] output 依次为 Q 个物理点、Q 个权重和 Q*vertices.size() 个迹值。
     * @pre 侧几何和求积数据已验证，输出与输入及其他输出区域独立。
     * @throws emberfield::fem::EvaluationError 物理点或权重不可表示，错误带有母元、侧号和积分点号。
     * @see emberfield::algorithms::fem::facetGeometry
     *
     * @code{.cpp}
     * const auto vertices = std::span(facet.vertices_).first(2);
     * PhysicalIntegrationOutput output{points, weights, traceValues};
     * mapFacetIntegration(2, use, vertices, facet.surfaceJacobian_, referencePoints, referenceWeights, output);
     * @endcode
     */
    void mapFacetIntegration(unsigned dimension, mesh::FacetUse use, std::span<const std::array<double, 3>> vertices,
                             double surfaceJacobian, std::span<const std::array<double, 3>> referencePoints,
                             std::span<const double> referenceWeights, PhysicalIntegrationOutput output);
} // namespace emberfield::algorithms::fem
