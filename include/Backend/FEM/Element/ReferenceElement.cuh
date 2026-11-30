/**
 * @file include/Backend/FEM/Element/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 公开受支持的参考有限元查询和基函数求值入口。
 *
 * @details 参考有限元按参考单纯形、基族和阶次确定局部插值位置、迹映射及基函数。Backend
 * 负责给调用方返回可使用的对象，具体求值步骤交给 Core。
 *
 * 网格拓扑的实际连通顺序及物理坐标属于空间与几何准备阶段。参考数据可供多个物理单元共享。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
namespace emberfield::fem {
    /*!
     * @brief 在多个参考坐标求值一阶基函数及其参考梯度。
     *
     * @details
     * 先选择有限元键对应的参考元素，再按输入点顺序求值。每行基值依局部编号排列，梯度以同一顺序保存其参考分量。
     *
     * 结果是独立数据表，可供物理积分做坐标及梯度变换。点输入属于参考域的约定，单位和仿射缩放由物理几何步骤承担。
     * @param[in] key 已注册的有限元键。
     * @param[in] points 三分量参考坐标，二维第三分量须为0。
     * @pre 坐标有限，允许域外外插；空输入合法。
     * @return 独立拥有的表；不借用输入，无设备同步和可变缓存。
     * @throws std::invalid_argument 未知键或非法坐标；length_error表长度溢出；
     * overflow_error有限坐标导致求值溢出；分配异常传播，失败不发布部分表。
     *
     * @code{.cpp}
     * auto table = evaluateBasis(key, referenceElement(key).interpolationPoints());
     * @endcode
     */
    [[nodiscard]] BasisTable evaluateBasis(const ElementKey& key, std::span<const std::array<double, 3>> points);
} // namespace emberfield::fem
