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
     *
     * @details 对每个参考点计算仿射坐标 x = x0 + Jξ。以 Jacobian 行列式绝对值缩放参考权，并以逆 Jacobian
     * 的转置将各参考梯度变换为物理梯度。
     *
     * 点坐标只写入 dimension
     * 个活动分量。体梯度输出按点、局部基函数和物理分量展平，便于下游逐点热积分。数值转换失败会携带母元和积分点，已写部分由调用者丢弃。
     *
     * @throws EvaluationError 变换结果非有限，或正物理权重在转换后成为零。
     *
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
     *
     * @details 使用参考点计算线段或三角形的重心权重，以有序侧顶点的加权组合得到物理积分坐标。物理权重由参考权乘侧
     * Jacobian，迹值按同一顶点顺序保存。
     *
     * 输出的 gradients_
     * 槽在此入口承载迹基函数值，长度等于积分点数乘侧顶点数。母元维度决定每个点写入的坐标分量，单元和侧号用于定位异常。
     *
     * @throws EvaluationError 侧坐标或物理权重不可表示。
     *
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
