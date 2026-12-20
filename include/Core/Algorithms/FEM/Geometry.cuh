/**
 * @file include/Core/Algorithms/FEM/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造仿射单纯形和物理侧几何。
 *
 * @details 利用母单元顶点及几何门槛求
 * Jacobian、逆变换、测度和侧法向。单元与侧几何写入调用方输出，供物理积分借用。共享侧的两份几何可另行比较测度及外法向。
 */
/**
 * @namespace emberfield::algorithms
 * @brief 定义按计算步骤组织、借用执行资源的算法。
 *
 * @details 有限元算法包括参考基、顶点编号、仿射映射、物理积分及装配。各入口按数据流
 * 接收网格、几何、模板或设备映射，结果或工作区由调用方保存。
 */

#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <Core/DataStructure/FEM/Geometry.cuh>

namespace emberfield::algorithms::fem {
    /*!
     * @brief 构造线性单纯形从参考坐标到米制坐标的仿射映射。
     *
     * @details 按连接顺序读取顶点并乘坐标比例。二维单元先检查缩放后的 z，再将其置零。
     * 以顶点 0 为原点，Jacobian 的第 j 列取顶点 j+1 与原点的坐标差。
     * 两种维数均保留网格的局部顶点顺序，供参考基与后续自由度映射使用。
     *
     * @par 退化检查与尺度恢复
     * 求所有顶点对中的最大边长 L。用 J/L 做部分主元 LU，检查主元及无量纲行列式。
     * 三角求解得到归一化逆矩阵，再除以 L 得到 J 的逆。条件估计为归一化矩阵及其逆的
     * Frobenius 范数之积，用于识别形状病态的单元。行交换只作用于分解。
     * 由行列式符号记录取向，用绝对值乘 L 的 d 次幂恢复物理行列式。
     * 三角形面积为绝对行列式的一半，四面体体积为其六分之一。
     *
     * @param[in] mesh 保存顶点和连接的只读网格。
     * @param[in] cell 同一网格中的有效单元引用。
     * @param[in] dimension 空间维数，取 2 或 3。
     * @param[in] options 已验证的坐标比例、平面容差、退化与条件数门槛。
     * @param[out] output 首先重置，再写入维数、米制顶点、行主序矩阵、取向及几何质量。
     * @pre 单元按参考元素顺序恰有 dimension+1 个有效顶点。选项与维数相符。
     * @throws emberfield::fem::EvaluationError 米制坐标、边长、逆映射或正测度不可表示，或单元超出平面、退化或病态。
     * @note 数值检查失败时 output 可能只完成部分写入。
     *
     * @code{.cpp}
     * // cell 是 mesh 中按参考顺序连接的三角形，options 使用 XY 平面坐标。
     * AffineGeometryData geometry;
     * cellGeometry(mesh, cell, 2, options, geometry);
     * const auto areaM2 = geometry.measure_;
     * const auto orientation = geometry.orientation_;
     * @endcode
     * @see emberfield::algorithms::fem::mapCellIntegration
     */
    void cellGeometry(const mesh::Mesh& mesh, mesh::CellRef cell, unsigned dimension,
                      const emberfield::fem::GeometryOptions& options, AffineGeometryData& output);
    /*!
     * @brief 由母单纯形的局部侧顶点计算外向单位法向和侧测度。
     *
     * @details 按 local 的顺序复制侧顶点，以其中第一个顶点为侧原点。二维用单位线段切向
     * 旋转得到候选法向，侧 Jacobian 为线段长。三维先求两条单位边的叉积，
     * 再用两条原边长恢复叉积模长作为侧 Jacobian。三角形侧面积是该模长的一半。
     *
     * @par 外向定向与检验
     * 找到母元中唯一未列在 local 中的顶点。用指向该顶点的向量除以母元最大边长，
     * 与候选法向作内积。内积为正时翻转法向，绝对值过小则无法稳定定向。
     * 最后检查单位长度和与各侧切向的正交性。二维输出线段长，二维模型的厚度由热积分使用。
     *
     * @param[in] cell 用于诊断的母单元身份。
     * @param[in] vertices 母元原序米制顶点，三角形三项，四面体四项。
     * @param[in] edgeScale 母元最大边长，有限正值，单位 m。
     * @param[in] side 用于诊断的母元局部侧号。
     * @param[in] local 有序且互异的母元顶点编号，分别为两项或三项。
     * @param[in] options 已验证的数值门槛，定向与法向分别使用 detTolerance_ 和 normalTolerance_。
     * @param[out] output 先重置，再写入侧顶点、法向、侧 Jacobian 和边长或面积。
     * @pre 母元几何已验证，local 对应该侧且所有编号在 vertices 范围内。
     * @throws emberfield::fem::EvaluationError 侧边或侧面退化、正测度不可表示，或法向定向和正交性检查失败。
     * @note 异常可能留下部分侧几何。
     *
     * @code{.cpp}
     * // geometry 来自同一三角形母元，localVertices 是该侧有序的两个局部顶点编号。
     * const auto vertices = std::span(geometry.vertices_).first(3);
     * FacetGeometryData facet;
     * facetGeometry(cell, vertices, geometry.edgeScale_, side, localVertices, options, facet);
     * const auto lengthM = facet.measure_;
     * @endcode
     * @see emberfield::algorithms::fem::mapFacetIntegration
     */
    void facetGeometry(mesh::CellRef cell, std::span<const std::array<double, 3>> vertices, double edgeScale,
                       std::size_t side, std::span<const std::size_t> local,
                       const emberfield::fem::GeometryOptions& options, FacetGeometryData& output);
    /*!
     * @brief 检查同一共享侧的两份几何记录能否配对。
     *
     * @details 比较两个外法向之和的二范数，并以较大测度为分母计算测度相对差。
     * 两个结果均小于或等于同一无量纲容差时通过。调用方先按拓扑确认两个母元共用该侧。
     *
     * @param[in] firstNormal 第一个母元的有限单位外法向。
     * @param[in] firstMeasure 第一个母元的有限正侧测度。
     * @param[in] secondNormal 第二个母元的有限单位外法向。
     * @param[in] secondMeasure 第二个母元的有限正侧测度，与 firstMeasure 同单位。
     * @param[in] tolerance 有限非负的无量纲容差。
     * @retval true 法向与测度两项均通过。
     * @retval false 至少一项超出容差。
     */
    bool compatibleFacetGeometry(const std::array<double, 3>& firstNormal, double firstMeasure,
                                 const std::array<double, 3>& secondNormal, double secondMeasure, double tolerance);
} // namespace emberfield::algorithms::fem
