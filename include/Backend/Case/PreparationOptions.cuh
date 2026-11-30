/**
 * @file include/Backend/Case/PreparationOptions.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 记录热算例准备所用的几何判据和规模限制。
 *
 * @details
 * 选项由准备调用方配置，参与活动单元、自由度、侧关联和诊断规模检查。几何选项限制仿射单元可接受的数值范围；长度与温度单位取自已绑定模型。
 *
 * 几何、条件和联合工厂共享这组约束，调用者可用同一选项控制不同准备入口得到的候选。
 */
#pragma once
#include <cstddef>
#include <limits>
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::PreparationOptions
     * @brief 调用者控制的数值门槛与资源预算，不覆盖算例中的单位和厚度。
     * @code{.cpp}
     * PreparationOptions o;
     * o.maxCells_ = 10000;
     * @endcode
     */
    struct PreparationOptions {
        double detTolerance_{128 * std::numeric_limits<double>::epsilon()}; //!< 归一化退化门槛。
        double maxCondition_{1e12}; //!< Frobenius条件数上限。
        double normalTolerance_{1e-10}; //!< 法向反向残差门槛。
        std::size_t maxCells_{10000000}; //!< 活动单元上限。
        std::size_t maxDofs_{10000000}; //!< 全DOF上限。
        std::size_t maxFacetUses_{40000000}; //!< 母侧访问上限。
        std::size_t maxAssociations_{100000000}; //!< 所有条件展开访问合计上限。
        std::size_t maxDiagnostics_{100}; //!< 保存诊断上限，截断仍保留失败。
    };
    /*!
     * @brief 校验准备策略。
     *
     * @details
     * 按给定维度构造相容的几何检查输入，验证行列式门槛、条件数上限和法向容差。之后检查活动单元、全局自由度、侧、关联和诊断上限均为正。
     *
     * 该入口只验证准备策略。正式准备仍须结合算例提供的网格、坐标缩放和几何容差，才能判断具体问题是否可以执行。
     *
     * @throws std::invalid_argument 维度、几何阈值或资源限额非法。
     *
     * @param[in] options 策略。
     * @param[in] dimension 维数。
     * @pre 无。
     * @note 无返回值，非法策略抛invalid_argument。
     * @code{.cpp}
     * validatePreparationOptions(o, 2);
     * @endcode
     */
    void validatePreparationOptions(const PreparationOptions& options, unsigned dimension);
} // namespace emberfield::problem
