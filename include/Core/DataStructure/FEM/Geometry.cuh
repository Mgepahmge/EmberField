/**
 * @file include/Core/DataStructure/FEM/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义仿射几何的共享结果和接受门槛。
 *
 * @details
 * 几何值保存顶点、映射导数、条件数与测度信息，供准备和物理积分共享。容差与数值范围限制由调用方按活动维数配置。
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
     * @brief 设置仿射几何准备使用的坐标解释和数值门槛。
     *
     * @details 坐标先换算为米。二维模型检查顶点的离面距离并使用 XY 分量，
     * 三维模型保留 XYZ 分量。行列式门槛应用于按最大边长归一化后的 Jacobian。
     * 条件数上限和法向容差均为无量纲值。
     */
    struct GeometryOptions {
        GeometryFrame frame_{GeometryFrame::PlanarXY}; //!< XY平面或三维。
        double coordinateScale_{1}; //!< 原坐标到米的正比例。
        double planarTolerance_{1e-12}; //!< 二维离面坐标绝对值上限，单位 m。
        double detTolerance_{128 * std::numeric_limits<double>::epsilon()}; //!< 归一化行列式绝对值的退化门槛。
        double maxCondition_{1e12}; //!< Frobenius 条件数上限。
        double normalTolerance_{1e-10}; //!< 单位法向、切向正交及相邻法向反向检查的无量纲容差。
    };
} // namespace emberfield::fem

namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::AffineGeometryData
     * @brief 保存一个单纯形的仿射映射、物理测度和几何质量指标。
     *
     * @details 对维数 d，vertices_ 的前 d+1 项按原单元顶点顺序存储。
     * Jacobian 的第 j 列为从首顶点指向第 j+1 个顶点的边向量，二维仅使用 XY 分量。
     * 正逆矩阵均为紧凑行主序，前 d*d 项有效，索引步长为 d。
     * 后续积分用逆矩阵将参考梯度映射到物理域，并以 absoluteDeterminant_ 缩放参考权重。
     *
     * @par 尺度与定向
     * edgeScale_ 是物理单元最大边长，单位 m。normalizedDeterminant_ 保留归一化矩阵行列式的符号，
     * orientation_ 取该符号的 ±1。absoluteDeterminant_ 恢复物理尺度并取绝对值。
     * 物理单元测度等于该绝对值除以 2（三角形）或 6（四面体）。
     * conditionEstimate_ 保存 Jacobian 的 Frobenius 条件数估计。
     * 默认初始化可用作算法输出缓冲，字段在几何计算成功后才构成有效结果。
     */
    struct AffineGeometryData {
        mesh::CellRef cell_; //!< 单元身份。
        unsigned dimension_{}; //!< 2或3。
        std::array<std::array<double, 3>, 4> vertices_{}; //!< 原序米制顶点。
        std::array<double, 9> jacobian_{}, //!< 行主序 Jacobian。
            inverseJacobian_{}; //!< 行主序逆 Jacobian。
        double edgeScale_{}, //!< 物理单元最大边长，单位 m。
            normalizedDeterminant_{}, //!< 归一化 Jacobian 行列式。
            absoluteDeterminant_{}, //!< 物理 Jacobian 行列式的绝对值。
            measure_{}, //!< 物理单元测度。
            conditionEstimate_{}; //!< Jacobian 的 Frobenius 条件数估计。
        int orientation_{}; //!< 物理映射的定向符号，成功后为 +1 或 -1。
    };

    /**
     * @struct emberfield::algorithms::fem::FacetGeometryData
     * @brief 保存母单元一侧的米制顶点、外法向和积分尺度。
     *
     * @details 母元维数为 d，前 d 个顶点沿该侧的局部顺序有效。
     * 二维记录边长，三维侧 Jacobian 为三角形面积的两倍。
     * 权重映射使用 surfaceJacobian_，而 measure_ 直接给出边长或面积。
     * 二维厚度在热积分阶段另行计入。
     */
    struct FacetGeometryData {
        unsigned dimension_{}; //!< 母元维数。
        std::array<std::array<double, 3>, 3> vertices_{}; //!< 侧局部顺序米制顶点。
        std::array<double, 3> normal_{}; //!< 单位外法向。
        double surfaceJacobian_{}, //!< 侧映射 Jacobian。
            measure_{}; //!< 物理侧测度。
    };
} // namespace emberfield::algorithms::fem
