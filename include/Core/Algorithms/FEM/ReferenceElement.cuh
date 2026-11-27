/**
 * @file include/Core/Algorithms/FEM/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在借用输出上求值P1参考基与梯度。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
namespace emberfield::algorithms::fem {
    /*!
     * @brief 原位求值参考基；保持输入次序，允许域外外插。
     * @param[in] key 已注册的P1键。
     * @param[in] points 只读参考坐标。
     * @param[in] values 可写Q*n基值。
     * @param[in] gradients 可写Q*n*d参考梯度。
     * @pre 输出容量精确，互不交叠且不与输入交叠。
     * @note 无；未知键、非法坐标invalid_argument，溢出overflow_error；失败输出可部分修改。
     * @code
     * evaluateBasis(key,points,values,gradients);
     * @endcode
     */
    void evaluateBasis(const emberfield::fem::ElementKey& key, std::span<const std::array<double, 3>> points,
                       std::span<double> values, std::span<double> gradients);
} // namespace emberfield::algorithms::fem
