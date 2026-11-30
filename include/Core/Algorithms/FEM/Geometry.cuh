/**
 * @file include/Core/Algorithms/FEM/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造仿射单纯形和物理侧几何。
 *
 * @details 利用母单元顶点及几何门槛求
 * Jacobian、逆变换、测度和侧法向。单元和侧的中间量写入调用方输出；公共侧可另外比较两侧测度及法向一致性。
 */
/**
 * @namespace emberfield::algorithms
 * @brief 定义按计算步骤组织、借用执行资源的算法。
 */

#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <Core/DataStructure/FEM/Geometry.cuh>
namespace emberfield::algorithms::fem {
    /*!
     * @brief 计算尺度归一化主元LU及映射质量，写入输出。
     *
     * @details 将网格节点按坐标比例转换为米制位置。二维时先检查各节点到 XY 平面的距离，再使用平面坐标。以最大边长归一化
     * Jacobian，并用部分主元 LU 检查退化、求归一化行列式与逆矩阵。
     *
     * 主元交换仅作用于分解工作区，原顶点和局部自由度顺序保持一致。恢复实际逆映射与测度时检查有限性和量级，输出的取向与正测度分别保存。失败时输出可能已填入部分几何量，不应发布。
     *
     * @throws EvaluationError 节点超出平面或数值范围，单元退化、病态或正测度无法表示。
     *
     * @param[in] mesh 网格。
     * @param[in] cell 单元。
     * @param[in] dimension 2或3。
     * @param[in] options 已验证策略。
     * @param[out] output 接收仿射映射及几何质量数据。
     * @pre 单元是d+1节点单纯形，策略已验证。
     * @note 无；退化、非平面或范围失败抛EvaluationError。
     * @code
     * cellGeometry(mesh,cell,d,options,output);
     * @endcode
     */
    void cellGeometry(const mesh::Mesh& mesh, mesh::CellRef cell, unsigned dimension,
                      const emberfield::fem::GeometryOptions& options, AffineGeometryData& output);
    /*!
     * @brief 计算母元外向侧的测度与法向。
     *
     * @details 按 local
     * 从母元顶点取出侧顶点。用母元尺度归一化边向量，在线段或三角形上分别形成法向，并根据母元的对顶点确定外向符号。
     *
     * 将侧测度恢复到米制尺度。输出保存参考侧到物理侧的测度比例以及相应边长或面积，供自然边界积分共享；二维截面厚度由热积分
     * 处理。
     *
     * @throws EvaluationError 侧退化、法向无法确定或几何测度无法表示。
     *
     * @param[in] cell 母元身份。
     * @param[in] vertices 母元有序顶点。
     * @param[in] edgeScale 最大边长。
     * @param[in] side 侧序号。
     * @param[in] local 迹基到母元的局部编号。
     * @param[in] options 策略。
     * @param[out] output 可写数值结果。
     * @pre vertices长d+1、local长d，母元映射已验证，编号合法。
     * @note 无；法向/数值失败抛EvaluationError。
     * @code
     * facetGeometry(cell,vertices,edge,side,local,options,output);
     * @endcode
     */
    void facetGeometry(mesh::CellRef cell, std::span<const std::array<double, 3>> vertices, double edgeScale,
                       std::size_t side, std::span<const std::size_t> local,
                       const emberfield::fem::GeometryOptions& options, FacetGeometryData& output);
    /*!
     * @brief 比较共享侧的法向和测度是否相容。
     *
     * @details
     * 两个母元的外法向应互为反向。在已归一化的输入上，先检查两法向和的二范数，再检查测度差相对于较大测度的比例。两者都落在容差内才接受。
     *
     * 该检查用于完成两个独立仿射侧的构造之后。拓扑身份和母元是否互异由调用方另行校验。
     * @param[in] firstNormal 第一个母元的单位外法向。
     * @param[in] firstMeasure 第一个侧的正物理测度。
     * @param[in] secondNormal 第二个母元的单位外法向。
     * @param[in] secondMeasure 第二个侧的正物理测度。
     * @param[in] tolerance 法向残差和相对测度差的无量纲阈值。
     * @return 两个几何判据都满足时返回 true。
     *
     * @code{.cpp}
     * const bool compatible = compatibleFacetGeometry(n1, area1, n2, area2, tolerance);
     * @endcode
     */
    bool compatibleFacetGeometry(const std::array<double, 3>& firstNormal, double firstMeasure,
                                 const std::array<double, 3>& secondNormal, double secondMeasure, double tolerance);
} // namespace emberfield::algorithms::fem
