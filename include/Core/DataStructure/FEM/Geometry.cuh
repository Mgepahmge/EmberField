/** @file Geometry.cuh @brief 固定容量仿射几何计算结果及策略。 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <array>
#include <limits>
namespace emberfield::fem {
    /** @brief 坐标解释，不把任意嵌入曲面自动当平面。 */
    enum class GeometryFrame { PlanarXY, SolidXYZ };
    /** @brief 坐标与数值质量选项；入口统一验证。
     * @code GeometryOptions o; o.coordinateScale_=1e-3; @endcode */
    struct GeometryOptions {
        GeometryFrame frame_{GeometryFrame::PlanarXY}; ///< XY平面或三维。
        double coordinateScale_{1}; ///< 原坐标到米的正比例。
        double planarTolerance_{1e-12}; ///< 二维z容差，米。
        double detTolerance_{128 * std::numeric_limits<double>::epsilon()}; ///< 无量纲退化门槛。
        double maxCondition_{1e12}; ///< Frobenius条件数上限。
        double normalTolerance_{1e-10}; ///< 相邻法向反向残差上限。
    };
} // namespace emberfield::fem
namespace emberfield::algorithms::fem {
    /** @brief 单纯形几何的有界数值输出，数组分别使用d+1和d*d前缀。
     * @code AffineGeometryData output{}; @endcode */
    struct AffineGeometryData {
        mesh::CellRef cell_; ///< 单元身份。
        unsigned dimension_{}; ///< 2或3。
        std::array<std::array<double, 3>, 4> vertices_{}; ///< 原序米制顶点。
        std::array<double, 9> jacobian_{}, inverseJacobian_{}; ///< 行主序映射及逆。
        double edgeScale_{}, normalizedDeterminant_{}, absoluteDeterminant_{}, measure_{},
            conditionEstimate_{}; ///< 质量及测度。
        int orientation_{}; ///< 有向映射符号。
    };
    /** @brief 侧几何的有界数值输出，前d个顶点有效。@code FacetGeometryData output{}; @endcode */
    struct FacetGeometryData {
        unsigned dimension_{}; ///< 母元维数。
        std::array<std::array<double, 3>, 3> vertices_{}; ///< 侧局部顺序米制顶点。
        std::array<double, 3> normal_{}; ///< 单位外法向。
        double surfaceJacobian_{}, measure_{}; ///< 正侧Jacobian及测度。
    };
} // namespace emberfield::algorithms::fem
