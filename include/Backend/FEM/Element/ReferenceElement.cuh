/**
 * @file include/Backend/FEM/Element/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为参考三角形和四面体生成连续一阶形函数数值表。
 *
 * @details
 * Backend 按点数、局部自由度数和维数分配结果，再借助 Core
 * 求值。物理积分入口借用这些参考值，将梯度变换到单元的物理坐标。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>

namespace emberfield::fem {
    /*!
     * @brief 按给定参考点顺序求 P1 基函数及参考梯度。
     *
     * @details
     * 支持连续 Lagrange 一阶三角形和四面体。首个形函数等于 1
     * 减参考坐标有效分量之和。其余形函数依次等于每个有效分量。梯度在所有点上相同，首个形函数各分量为
     * −1，其余对应单位坐标向量。允许对有限域外坐标做线性外插。
     *
     * @par 数组与有效范围
     * 设局部自由度数为 N、维数为 D。形函数值以 q × N + a 索引，梯度分量以 (q × N + a) × D + i 索引，其中 q、a、i
     * 分别为点、局部自由度和参考方向。空点集返回元素元数据与空数组。结果按值持有主机数组。
     *
     * @par 参考坐标与局部编号
     *
     * 三角形以 (0, 0)、(1, 0)、(0, 1) 为三个参考顶点，四面体再加入 (0, 0, 1)。在第 a 个顶点，编号 a 的形函数取
     * 1，其余取 0。域外点可能产生负基值或大于 1
     * 的基值，求值保持线性多项式。若需判断点是否位于物理单元内，应先按该单元的几何映射取得参考坐标，再用相应的定位判据检查。
     *
     * 参考梯度对参考坐标求导。需要物理梯度时，可由 evaluateCellIntegration() 结合逆 Jacobian 完成变换。
     *
     * @param[in] key 参考拓扑族、基函数族和阶次。
     * @param[in] points 有限的三分量参考坐标，二维第三分量须为零。
     * @return 独立拥有的参考基表。
     * @throws std::invalid_argument 参考元素键或坐标分量非法。
     * @throws std::length_error 表长度乘法溢出。
     * @throws std::overflow_error 有限坐标的形函数值不可表示。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * double firstTriangleBasisAtCenter() {
     *     const emberfield::fem::ElementKey key{
     *         emberfield::mesh::CellFamily::Triangle,
     *         emberfield::fem::BasisFamily::ContinuousLagrange,
     *         1
     *     };
     *     const std::array<std::array<double, 3>, 1> points{{{1.0 / 3.0, 1.0 / 3.0, 0.0}}};
     *     const auto basis = emberfield::fem::evaluateBasis(key, points);
     *     return basis.values_.front();
     * }
     * @endcode
     */
    [[nodiscard]] BasisTable evaluateBasis(const ElementKey& key, std::span<const std::array<double, 3>> points);
} // namespace emberfield::fem
