/**
 * @file include/Core/DataStructure/Thermal/IntegrationView.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用物理积分表，避免算法依赖准备对象所有权。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <span>
namespace emberfield::thermal {
    /**
     * @struct emberfield::thermal::IntegrationView
     * @brief 单实体积分表的只读视图；所有span生命周期由Backend保持。
     * @code
     * IntegrationView view{n,q,d,degree,w,phi,grad,cell,{}};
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
