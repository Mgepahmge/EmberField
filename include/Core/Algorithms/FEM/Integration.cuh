/**
 * @file include/Core/Algorithms/FEM/Integration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将参考规则映射到显式可写的物理积分表。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <array>
#include <span>
namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::AffineMapView
     * @brief 仿射映射的借用视图。
     * @code
     * AffineMapView view{cell,vertices,jacobian,inverse,det};
     * @endcode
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
     * @brief 可写物理积分表。
     * @code
     * PhysicalIntegrationOutput output{points,weights,values};
     * @endcode
     */
    struct PhysicalIntegrationOutput {
        std::span<std::array<double, 3>> points_; //!< 输出物理坐标。
        std::span<double> physicalWeights_; //!< 输出正权。
        std::span<double> gradients_; //!< 体梯度或侧迹基。
    };
    /*!
     * @brief 原位变换单元点、权及梯度。
     * @param[in] dimension 2或3。
     * @param[in] dofs 局部基数。
     * @param[in] geometry 借用几何。
     * @param[in] referencePoints 参考点。
     * @param[in] referenceWeights 参考正权。
     * @param[in] referenceGradients 参考梯度。
     * @param[out] output 输出，各长度分别Q、Q、Q*dofs*dimension。
     * @pre 几何及参考基已验证，所有数组形状相符且输出不与输入交叠。
     * @note 无；非有限或正权下溢抛EvaluationError。
     * @code
     * mapCellIntegration(d,n,g,p,w,grad,out);
     * @endcode
     */
    void mapCellIntegration(unsigned dimension, std::size_t dofs, AffineMapView geometry,
                            std::span<const std::array<double, 3>> referencePoints,
                            std::span<const double> referenceWeights, std::span<const double> referenceGradients,
                            PhysicalIntegrationOutput output);
    /*!
     * @brief 原位变换侧点、权及线性迹基。
     * @param[in] dimension 母元维度。
     * @param[in] use 母侧身份。
     * @param[in] vertices 有序侧顶点。
     * @param[in] surfaceJacobian 正侧映射测度。
     * @param[in] referencePoints 参考点。
     * @param[in] referenceWeights 参考正权。
     * @param[out] output 输出，各长度Q、Q、Q*顶点数。
     * @pre 已验证线段或三角形侧，形状相符且无读写别名。
     * @note 无；不可表示的积分量抛EvaluationError。
     * @code
     * mapFacetIntegration(d,use,v,j,p,w,out);
     * @endcode
     */
    void mapFacetIntegration(unsigned dimension, mesh::FacetUse use, std::span<const std::array<double, 3>> vertices,
                             double surfaceJacobian, std::span<const std::array<double, 3>> referencePoints,
                             std::span<const double> referenceWeights, PhysicalIntegrationOutput output);
} // namespace emberfield::algorithms::fem
