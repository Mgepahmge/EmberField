/**
 * @file include/Core/DataStructure/FEM/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 固定容量仿射几何计算结果及策略。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <array>
#include <limits>
namespace emberfield::fem {
    /**
     * @enum GeometryFrame
     * @brief 坐标解释，不把任意嵌入曲面自动当平面。
     */
    enum class GeometryFrame {
        PlanarXY, //!< 使用 XY 平面坐标。
        SolidXYZ //!< 使用 XYZ 实体坐标。
    };
    /**
     * @struct emberfield::fem::GeometryOptions
     * @brief 坐标与数值质量选项；入口统一验证。
     * @code
     * GeometryOptions o; o.coordinateScale_=1e-3;
     * @endcode
     */
    struct GeometryOptions {
        GeometryFrame frame_{GeometryFrame::PlanarXY}; //!< XY平面或三维。
        double coordinateScale_{1}; //!< 原坐标到米的正比例。
        double planarTolerance_{1e-12}; //!< 二维z容差，米。
        double detTolerance_{128 * std::numeric_limits<double>::epsilon()}; //!< 无量纲退化门槛。
        double maxCondition_{1e12}; //!< Frobenius条件数上限。
        double normalTolerance_{1e-10}; //!< 相邻法向反向残差上限。
    };
} // namespace emberfield::fem
namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::AffineGeometryData
     * @brief 单纯形几何的有界数值输出，数组分别使用d+1和d*d前缀。
     * @code
     * AffineGeometryData output{};
     * @endcode
     */
    struct AffineGeometryData {
        mesh::CellRef cell_; //!< 单元身份。
        unsigned dimension_{}; //!< 2或3。
        std::array<std::array<double, 3>, 4> vertices_{}; //!< 原序米制顶点。
        std::array<double, 9> jacobian_{}, //!< 行主序 Jacobian。
            inverseJacobian_{}; //!< 行主序逆 Jacobian。
        double edgeScale_{}, //!< 最大边长。
            normalizedDeterminant_{}, //!< 归一化 Jacobian 行列式。
            absoluteDeterminant_{}, //!< 物理 Jacobian 行列式的绝对值。
            measure_{}, //!< 物理单元测度。
            conditionEstimate_{}; //!< 质量及测度。
        int orientation_{}; //!< 有向映射符号。
    };
    /**
     * @struct emberfield::algorithms::fem::FacetGeometryData
     * @brief 侧几何的有界数值输出，前d个顶点有效。
     * @code
     * FacetGeometryData output{};
     * @endcode
     */
    struct FacetGeometryData {
        unsigned dimension_{}; //!< 母元维数。
        std::array<std::array<double, 3>, 3> vertices_{}; //!< 侧局部顺序米制顶点。
        std::array<double, 3> normal_{}; //!< 单位外法向。
        double surfaceJacobian_{}, //!< 侧映射 Jacobian。
            measure_{}; //!< 物理侧测度。
    };
} // namespace emberfield::algorithms::fem
