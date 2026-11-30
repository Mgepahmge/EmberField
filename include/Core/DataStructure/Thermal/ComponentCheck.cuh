/**
 * @file include/Core/DataStructure/Thermal/ComponentCheck.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 表示单个连通热分量的载荷和锚定状态。
 *
 * @details 结果区分规定温度、正对流和容量带来的锚定，并保存代数和、绝对和及相容判定。上层据此区分不唯一与载荷不平衡。
 */
#pragma once
#include <cstddef>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::ComponentCheck
     * @brief 单个编号共现分量的热锚定与载荷兼容性。
     * @details 兼容性仅描述常数零空间的载荷平衡，不替代任意矩阵的正定性认证。
     * @code
     * if(!c.anchored()) inspect(c.netLoad_);
     * @endcode
     */
    struct ComponentCheck {
        std::size_t component_{}; //!< 分量编号。
        std::size_t dofCount_{}; //!< 分量自由度数。
        bool hasDirichlet_{}; //!< 存在规定温度。
        bool hasPositiveConvection_{}; //!< 存在正换热系数。
        bool hasCapacity_{}; //!< 瞬态正体热容。
        bool loadCompatible_{}; //!< 净载荷在指定平衡容差内。
        long double netLoad_{}; //!< 分量载荷代数和W。
        long double absoluteLoad_{}; //!< 分量载荷绝对值和W。
        /*!
         * @brief 查询常数模式是否被锚定，无参数无额外前提。
         * @return 三种锚定任一存在。
         * @code
         * bool ok=c.anchored();
         * @endcode
         */
        [[nodiscard]] bool anchored() const noexcept { return hasDirichlet_ || hasPositiveConvection_ || hasCapacity_; }
    };
} // namespace emberfield::problem
