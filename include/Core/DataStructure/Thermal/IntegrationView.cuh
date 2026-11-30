/**
 * @file include/Core/DataStructure/Thermal/IntegrationView.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 描述体或侧热积分所借用的数组布局。
 *
 * @details 视图关联局部自由度、求积点和物理维数，给出权重、基值及梯度的访问方式。数据所有权由几何积分表或设备批次保持。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <span>
namespace emberfield::thermal {
    /**
     * @struct emberfield::thermal::IntegrationView
     * @brief 借用单个单元或边界侧的物理积分数据。
     *
     * @details 每个积分点对应一个物理权重及一组局部基函数值。体积分的梯度按点、
     * 基函数、空间维数展平，侧积分按迹基函数编号读取基值，梯度可以为空。
     * 权重已包含几何映射的测度，二维厚度由各热积分入口单独处理。
     *
     * 视图与积分表共享同一局部次序，复制视图只复制跨度与身份。
     * 原积分表应在使用期间保持有效，数值异常可通过母单元与可选局部侧号定位。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 以下数组由调用者持有，按同一单元的积分点排列。
     * const IntegrationView view{dofs, points, dimension, degree, weights, values, gradients, cell, {}};
     * // 后续导热与容量积分可借用同一视图。
     * @endcode
     */
    struct IntegrationView {
        std::size_t dofs_, //!< 局部自由度数。
            points_; //!< 积分点数。
        unsigned dimension_, //!< 母单元维数。
            degree_; //!< 积分精度阶。
        std::span<const double> weights_, //!< 积分点的物理权重。
            values_, //!< 按点和局部基函数排列的形函数值。
            gradients_; //!< 按点、基函数和维数排列的梯度，侧表可为空。
        mesh::CellRef cell_; //!< 诊断实体身份。
        std::optional<std::size_t> side_; //!< 侧编号，体为空。
    };
} // namespace emberfield::thermal
