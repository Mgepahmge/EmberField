/** @file Integration.cuh @brief 将参考规则映射到显式可写的物理积分表。 */
#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <array>
#include <span>
namespace emberfield::algorithms::fem {
    /** @brief 仿射映射的借用视图。@code AffineMapView view{cell,vertices,jacobian,inverse,det}; @endcode */
    struct AffineMapView {
        mesh::CellRef cell_; ///< 母单元身份。
        std::span<const std::array<double, 3>> vertices_; ///< 原序顶点。
        std::span<const double> jacobian_, inverse_; ///< 行主序J及逆。
        double determinant_; ///< 绝对物理行列式。
    };
    /** @brief 可写物理积分表。@code PhysicalIntegrationOutput output{points,weights,values}; @endcode */
    struct PhysicalIntegrationOutput {
        std::span<std::array<double, 3>> points_; ///< 输出物理坐标。
        std::span<double> physicalWeights_; ///< 输出正权。
        std::span<double> gradients_; ///< 体梯度或侧迹基。
    };
    /** @brief 原位变换单元点、权及梯度。
     * @param dimension 2或3。@param dofs 局部基数。@param geometry 借用几何。
     * @param referencePoints 参考点。@param referenceWeights 参考正权。@param referenceGradients 参考梯度。
     * @param output 输出，各长度分别Q、Q、Q*dofs*dimension。
     * @pre 几何及参考基已验证，所有数组形状相符且输出不与输入交叠。
     * @note 无；非有限或正权下溢抛EvaluationError。@code mapCellIntegration(d,n,g,p,w,grad,out); @endcode */
    void mapCellIntegration(unsigned dimension, std::size_t dofs, AffineMapView geometry,
                            std::span<const std::array<double, 3>> referencePoints,
                            std::span<const double> referenceWeights, std::span<const double> referenceGradients,
                            PhysicalIntegrationOutput output);
    /** @brief 原位变换侧点、权及线性迹基。
     * @param dimension 母元维度。@param use 母侧身份。@param vertices 有序侧顶点。
     * @param surfaceJacobian 正侧映射测度。@param referencePoints 参考点。@param referenceWeights 参考正权。
     * @param output 输出，各长度Q、Q、Q*顶点数。
     * @pre 已验证线段或三角形侧，形状相符且无读写别名。
     * @note 无；不可表示的积分量抛EvaluationError。@code mapFacetIntegration(d,use,v,j,p,w,out); @endcode */
    void mapFacetIntegration(unsigned dimension, mesh::FacetUse use, std::span<const std::array<double, 3>> vertices,
                             double surfaceJacobian, std::span<const std::array<double, 3>> referencePoints,
                             std::span<const double> referenceWeights, PhysicalIntegrationOutput output);
} // namespace emberfield::algorithms::fem
