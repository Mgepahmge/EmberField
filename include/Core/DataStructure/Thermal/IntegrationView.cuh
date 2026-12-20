/**
 * @file include/Core/DataStructure/Thermal/IntegrationView.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义局部热积分使用的几何与基函数借用视图。
 *
 * @details 体积分和边界侧积分通过同一布局读取求积权重与基函数数据。视图同时保留母单元及局部侧号，用于定位积分错误。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <span>

namespace emberfield::thermal {
    /**
     * @struct emberfield::thermal::IntegrationView
     * @brief 在局部热积分期间借用同一单元或侧的求积表。
     *
     * @details 设 n 为局部自由度数，q 为求积点数，d 为母单元维数。weights_ 包含 q 项，
     * values_ 包含 q * n 项。点 p 的第 a 个基函数值位于 values_[p * n + a]。
     * 体积分的物理梯度包含 q * n * d 项，分量 k 位于 gradients_[(p * n + a) * d + k]。
     * 侧积分使用侧的迹自由度与基值顺序，gradients_ 可为空，dimension_ 仍为母单元维数。
     *
     * @par 测度与厚度
     * 权重已经计入几何映射的物理测度。二维体积分使用面积权重，边界侧使用长度权重，
     * 由热积分入口再乘一次厚度。三维直接使用体积或表面积权重，积分入口的尺度取 1。
     * degree_ 保存求积规则的精度阶。系数样本应按同一个求积点次序传给积分入口。
     *
     * @par 借用与诊断
     * 视图按值复制时只复制跨度和定位信息。调用方须保证这些跨度符合声明的形状，
     * 且在整个积分期间保持有效。cell_ 和 side_ 提供错误定位信息，单元体积分的 side_ 为空。
     *
     * @par 使用示例
     * 对面积为 0.5 m² 的线性三角形，用重心单点规则组装常量体热源。局部载荷按三个基函数的顺序写入。
     * @code{.cpp}
     * #include <Core/Algorithms/Thermal/ElementIntegration.cuh>
     * #include <array>
     *
     * std::array<double, 3> integrateTriangleSource() {
     *     constexpr std::array weights{0.5};
     *     constexpr std::array values{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
     *     constexpr std::array gradients{-1.0, -1.0, 1.0, 0.0, 0.0, 1.0};
     *     constexpr std::array source{12.0};
     *     const emberfield::thermal::IntegrationView view{
     *         3, 1, 2, 1, weights, values, gradients, {0, 0}, {}};
     *
     *     std::array<double, 3> load{};
     *     emberfield::algorithms::thermal::integrateVolumeSource(view, source, 0.1, load);
     *     return load;
     * }
     * @endcode
     */
    struct IntegrationView {
        std::size_t dofs_, //!< 体或迹的局部自由度数。
            points_; //!< 积分点数。
        unsigned dimension_, //!< 母单元空间维数，热积分支持 2 或 3。
            degree_; //!< 求积规则的多项式精度阶。
        std::span<const double> weights_, //!< 逐点物理权重，含几何映射测度。
            values_, //!< 按点和局部基函数排列的形函数值。
            gradients_; //!< 按点、基函数及坐标分量排列的物理梯度，单位为 1/m。侧表可为空。
        mesh::CellRef cell_; //!< 母单元在网格中的位置，用于诊断。
        std::optional<std::size_t> side_; //!< 可选局部侧号，体积分时为空。
    };
} // namespace emberfield::thermal
