/** @file Geometry.cuh @brief 借用网格及固定容量输出的仿射映射与母侧外法向算法。 */
#pragma once
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <Core/DataStructure/FEM/Geometry.cuh>
namespace emberfield::algorithms::fem {
    /** @brief 计算尺度归一化主元LU及映射质量，写入输出。
     * @param mesh 网格。@param cell 单元。@param dimension 2或3。@param options 已验证策略。@param output
     * 可写数值结果。
     * @pre 单元是d+1节点单纯形，策略已验证。@note 无；退化、非平面或范围失败抛EvaluationError。
     * @code cellGeometry(mesh,cell,d,options,output); @endcode */
    void cellGeometry(const mesh::Mesh& mesh, mesh::CellRef cell, unsigned dimension,
                      const emberfield::fem::GeometryOptions& options, AffineGeometryData& output);
    /** @brief 计算母元外向侧的测度与法向。
     * @param cell 母元身份。@param vertices 母元有序顶点。@param edgeScale 最大边长。
     * @param side 侧序号。@param local 迹基到母元的局部编号。@param options 策略。@param output 可写数值结果。
     * @pre vertices长d+1、local长d，母元映射已验证，编号合法。@note 无；法向/数值失败抛EvaluationError。
     * @code facetGeometry(cell,vertices,edge,side,local,options,output); @endcode */
    void facetGeometry(mesh::CellRef cell, std::span<const std::array<double, 3>> vertices, double edgeScale,
                       std::size_t side, std::span<const std::size_t> local,
                       const emberfield::fem::GeometryOptions& options, FacetGeometryData& output);
} // namespace emberfield::algorithms::fem
