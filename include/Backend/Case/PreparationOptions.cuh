/**
 * @file include/Backend/Case/PreparationOptions.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义仿射热几何的数值阈值与条件准备预算。
 *
 * @details
 * 几何阈值约束归一化行列式、条件数和法向残差。算例定义提供坐标比例、二维厚度和绝对平面容差。
 */
#pragma once
#include <cstddef>
#include <limits>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::PreparationOptions
     * @brief 保存几何判据、条件展开预算和诊断容量。
     *
     * @details
     * 母侧按活动单元的局部侧计数，共享内侧有两个使用记录。条件准备在展开前累计活动行、体源成员、边界侧节点及瞬态单元自由度访问。约束与初温也各有独立的访问预算入口。
     *
     * @par 几何阈值及其单位
     *
     * 归一化行列式用于识别接近退化的映射，detTolerance_ 默认为机器 epsilon 的 128 倍。maxCondition_ 限制归一化 Jacobian
     * 与逆矩阵的 Frobenius 范数乘积，默认 1e12。normalTolerance_ 用于外法向的单位长度与相对切向正交性检查，默认
     * 1e-10。这三项为无量纲。绝对平面容差以米为单位，读取算例分析配置。
     *
     * @par 访问量的计数
     *
     * 邻接两个母单元的侧消耗两个母侧使用记录。体源成员数按各源覆盖的行累计，边界按每条关联的侧节点数累计。瞬态还需访问每个单元的局部自由度来建立前态，所以同一全局自由度可计入多次。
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
     * @brief 检查给定空间维数下的几何阈值与准备预算。
     *
     * @details
     * 按 dimension 选择二维 XY 平面或三维空间。行列式和法向阈值须有限且位于开区间 (0, 1)，Frobenius
     * 条件数上限须有限且至少为 dimension。五个计数上限须大于零。具体网格的质量由后续几何构建核对。
     *
     * 调用 prepareConditions() 或 prepareThermalCase()
     * 时，阈值和计数校验先于上下文或网格质量检查。合法配置下，实际算例超出活动单元或关联预算时，可从各准备结果的诊断读取原因。
     *
     * @param[in] options 待核对的几何阈值及计数限额。
     * @param[in] dimension 温度空间维数，取 2 或 3。
     * @throws std::invalid_argument 维数、几何阈值或计数非法。
     */
    void validatePreparationOptions(const PreparationOptions& options, unsigned dimension);
} // namespace emberfield::problem
