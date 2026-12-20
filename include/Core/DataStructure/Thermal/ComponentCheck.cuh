/**
 * @file include/Core/DataStructure/Thermal/ComponentCheck.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 记录单个热分量的锚定来源与载荷相容性。
 *
 * @details 诊断同时保留约束、正对流与容量标志，以及用于复核载荷平衡的两种和。Backend 用这些数据解释纯 Neumann
 * 稳态系统的失败原因。
 */
#pragma once
#include <cstddef>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::ComponentCheck
     * @brief 保存一个自由度连通分量的常数模式锚定和离散载荷诊断。
     *
     * @details 分量编号和自由度数来自装配计划的连通标签。规定温度、正对流或瞬态容量在对应路径中
     * 约束常数温度模式。容量标志由调用方按模型给出，并统一写入各分量。
     *
     * @par 载荷判定
     * 对该分量的每个自由度取已装配的载荷，分别累加有符号值和绝对值。若净载荷绝对值
     * 不超过绝对容差加上相对容差乘以 absoluteLoad_，则 loadCompatible_ 为真。
     * 该判定用于解释未锚定分量。净载荷平衡时常数偏移仍不唯一，失衡时方程不相容。
     * 锚定状态与相容标志分别计算。矩阵正定性由适用的求解前提保证。
     *
     * @see emberfield::algorithms::thermal::checkComponents
     */
    struct ComponentCheck {
        std::size_t component_{}; //!< 装配连通分量的零基编号。
        std::size_t dofCount_{}; //!< 分量自由度数。
        bool hasDirichlet_{}; //!< 至少一个自由度具有规定温度。
        bool hasPositiveConvection_{}; //!< 至少一个关联自由度参与正换热系数的对流项。
        bool hasCapacity_{}; //!< 由调用方提供的模型容量标志。
        bool loadCompatible_{}; //!< 净载荷绝对值在给定平衡容差内。
        long double netLoad_{}; //!< 分量各自由度的离散载荷代数和，单位 W。
        long double absoluteLoad_{}; //!< 先取各自由度离散载荷的绝对值再求和，单位 W。

        /*!
         * @brief 查询该分量是否具有常数模式锚定。
         * @return 规定温度、正对流或容量三项标志中任一项成立时为 true。
         */
        [[nodiscard]] bool anchored() const noexcept { return hasDirichlet_ || hasPositiveConvection_ || hasCapacity_; }
    };
} // namespace emberfield::problem
