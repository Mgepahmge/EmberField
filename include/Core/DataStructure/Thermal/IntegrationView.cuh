/** @file IntegrationView.cuh @brief 借用物理积分表，避免算法依赖准备对象所有权。 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <span>
namespace emberfield::thermal {
    /** @brief 单实体积分表的只读视图；所有span生命周期由Backend保持。
     * @code IntegrationView view{n,q,d,degree,w,phi,grad,cell,{}}; @endcode */
    struct IntegrationView {
        std::size_t dofs_, points_; ///< 局部DOF和积分点数。
        unsigned dimension_, degree_; ///< 母元维数及积分精度。
        std::span<const double> weights_, values_, gradients_; ///< 点权重、q*n基值及q*n*d梯度；侧无梯度。
        mesh::CellRef cell_; ///< 诊断实体身份。
        std::optional<std::size_t> side_; ///< 侧编号，体为空。
    };
} // namespace emberfield::thermal
