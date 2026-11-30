/**
 * @file include/Core/Algorithms/FEM/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在参考单纯形上求值一阶基函数。
 *
 * @details 算法使用参考坐标形成连续 Lagrange
 * 的重心形式，并写入调用方的基值和参考梯度数组。实际单元连接和物理坐标转换在后续几何层完成。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
namespace emberfield::algorithms::fem {
    /*!
     * @brief 在多个参考坐标求值一阶基函数及其参考梯度。
     *
     * @details
     * 先选择有限元键对应的参考元素，再按输入点顺序求值。每行基值依局部编号排列，梯度以同一顺序保存其参考分量。
     *
     * 结果是独立数据表，可供物理积分做坐标及梯度变换。点输入属于参考域的约定，单位和仿射缩放由物理几何步骤承担。
     * @param[in] key 已注册的P1键。
     * @param[in] points 只读参考坐标。
     * @param[in] values 可写Q*n基值。
     * @param[in] gradients 可写Q*n*d参考梯度。
     * @pre 输出容量精确，互不交叠且不与输入交叠。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * evaluateBasis(key,points,values,gradients);
     * @endcode
     */
    void evaluateBasis(const emberfield::fem::ElementKey& key, std::span<const std::array<double, 3>> points,
                       std::span<double> values, std::span<double> gradients);
} // namespace emberfield::algorithms::fem
