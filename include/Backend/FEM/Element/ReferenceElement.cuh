/**
 * @file include/Backend/FEM/Element/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 拥有参考基批量求值结果的Backend入口。
 *
 * @details 向上层提供有限元计算入口，管理准备阶段产生的数据。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
namespace emberfield::fem {
    /*!
     * @brief 计算参考基函数及参考梯度，不选择积分点或变换到物理坐标。
     * @param[in] key 已注册的有限元键。
     * @param[in] points 三分量参考坐标，二维第三分量须为0。
     * @pre 坐标有限，允许域外外插；空输入合法。
     * @return 独立拥有的表；不借用输入，无设备同步和可变缓存。
     * @throws std::invalid_argument 未知键或非法坐标；length_error表长度溢出；
     * overflow_error有限坐标导致求值溢出；分配异常传播，失败不发布部分表。
     * @code
     * auto table=evaluateBasis(key,referenceElement(key).interpolationPoints());
     * @endcode
     */
    [[nodiscard]] BasisTable evaluateBasis(const ElementKey& key, std::span<const std::array<double, 3>> points);
} // namespace emberfield::fem
