/**
 * @file include/Core/DataStructure/Thermal/Samples.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义温度后处理的设备样本与规约结果。
 *
 * @details 定长样本为 P1 梯度、边界功率和温度插值提供
 * DOF、权重、梯度与测度。布局可直接上传设备，规约数据按对应物理量返回。
 */
#pragma once
#include <cstdint>
namespace emberfield::thermal {
    /**
     * @struct emberfield::thermal::P1CellSample
     * @brief 一次主机准备的P1单元数据。
     * @code
     * P1CellSample c;
     * @endcode
     */
    struct P1CellSample {
        std::uint64_t dofs_[4]; //!< 有效局部DOF，长度dimension+1。
        double gradients_[12]; //!< a*3+k，二维z为0。
        unsigned dimension_; //!< 二或三。
        double volume_; //!< 含二维厚度的体积。
        double conductivity_; //!< 导热率。
        double capacity_; //!< 体热容，稳态0。
        double source_; //!< 合计体热源。
    };
    /**
     * @struct emberfield::thermal::P1CellValue
     * @brief 逐单元GPU重建后的主机结果。
     * @code
     * P1CellValue v;
     * @endcode
     */
    struct P1CellValue {
        double gradient_[3]; //!< 温度梯度。
        double flux_[3]; //!< 未乘厚度的热流密度。
        double minimum_; //!< 局部节点最小温度。
        double maximum_; //!< 局部节点最大温度。
        double integral_; //!< 体积温度积分。
        double energy_; //!< 储能。
    };
    /**
     * @struct emberfield::thermal::BoundaryPowerSample
     * @brief 已积分的侧面线性功率项。
     * @code
     * BoundaryPowerSample s;
     * @endcode
     */
    struct BoundaryPowerSample {
        std::uint64_t dofs_[3]; //!< 迹DOF。
        double weights_[3]; //!< ∫h Na，通量时为0。
        unsigned count_; //!< 二或三。
        double constant_; //!< ∫q或-∫hT∞。
    };
    /**
     * @struct emberfield::thermal::RegionStatistics
     * @brief 区域批归约结果。
     * @code
     * RegionStatistics s{};
     * @endcode
     */
    struct RegionStatistics {
        double minimum_, //!< 最低温度。
            maximum_, //!< 最高温度。
            integral_, //!< 温度体积分。
            energy_, //!< 储热量。
            volume_; //!< 积分域测度。
    };
    /**
     * @struct emberfield::thermal::TemperatureSample
     * @brief 节点或单纯形内插值项。
     * @code
     * TemperatureSample s{};
     * @endcode
     */
    struct TemperatureSample {
        std::uint64_t dofs_[4]; //!< 全局索引。
        double weights_[4]; //!< 非负重心权重，总和1。
        unsigned count_; //!< 1..4。
    };
} // namespace emberfield::thermal
