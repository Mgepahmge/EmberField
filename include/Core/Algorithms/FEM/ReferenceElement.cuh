/**
 * @file include/Core/Algorithms/FEM/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在参考单纯形上求值一阶基函数。
 *
 * @details Core 在调用方的宿主数组中填充基值及参考梯度。数据按点和局部基编号排列，
 * 可直接作为物理积分映射的输入。局部基的顺序与参考单纯形的顶点顺序相同。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>

namespace emberfield::algorithms::fem {
    /*!
     * @brief 在参考单纯形的给定点求一阶 Lagrange 基值与参考梯度。
     *
     * @details 先由 key 取得参考元素的维数 d 及局部基数 n。Triangle3 的 n 为 3，
     * Tet4 为 4。局部基 0 对应原点，其值为 1 减去活动坐标之和。其余基依次等于各活动坐标。
     * 基 0 的梯度每个分量都是 -1，其余基的梯度为相应坐标方向的单位向量。
     * 因此对同一参考元素，各积分点的梯度相同。
     *
     * @par 布局与输入范围
     * 对第 q 个点，基 a 的值写入 values[q*n+a]，其方向 k 的导数写入
     * gradients[(q*n+a)*d+k]。坐标与导数均采用参考域量纲。有限的域外坐标仍按线性多项式求值。
     * 每点先检查坐标，再写基值，最后写梯度。计算量为 O(Q*n*d)，其中 Q 为点数。
     *
     * @param[in] key 已登记的连续一阶三角形或四面体参考元素键。
     * @param[in] points Q 个有限参考坐标。二维要求第三分量为零。
     * @param[out] values 长度为 Q*n 的基值数组。
     * @param[out] gradients 长度为 Q*n*d 的参考梯度数组。
     * @pre 调用方预先校验容量，三个数组之间无读写重叠。
     * @throws std::invalid_argument 参考元素键不受支持，或点坐标不满足有限性或二维约束。
     * @throws std::overflow_error 基 0 的值超出可表示范围。
     * @note 异常可能留下部分结果。空点表对应两个空输出。
     *
     * @code{.cpp}
     * // triangleKey 是已登记的 Triangle3 一阶连续 Lagrange 键。
     * const std::array<std::array<double, 3>, 1> points{{{0.25, 0.5, 0.0}}};
     * std::array<double, 3> values{};
     * std::array<double, 6> gradients{};
     * evaluateBasis(triangleKey, points, values, gradients);
     * // values 为 [0.25, 0.25, 0.5]，梯度按基编号为 (-1,-1)、(1,0)、(0,1)。
     * @endcode
     * @see emberfield::algorithms::fem::mapCellIntegration
     */
    void evaluateBasis(const emberfield::fem::ElementKey& key, std::span<const std::array<double, 3>> points,
                       std::span<double> values, std::span<double> gradients);
} // namespace emberfield::algorithms::fem
