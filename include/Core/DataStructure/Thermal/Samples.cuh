/**
 * @file include/Core/DataStructure/Thermal/Samples.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义热场后处理使用的定长样本和规约记录。
 *
 * @details 样本按单元、边界侧或温度探针存放，字段直接随批次传到设备。结果包含单元梯度、热流密度、温度积分及区域统计。
 */
#pragma once
#include <cstdint>

namespace emberfield::thermal {
    /**
     * @struct emberfield::thermal::P1CellSample
     * @brief 提供重建一个线性三角形或四面体温度场所需的几何、编号及物性。
     *
     * @details 设 d 为单元维数，前 d + 1 个索引给出温度向量中的自由度位置。
     * 每个基函数对应三个连续梯度分量，按 x、y、z 排列。二维样本的 z 分量置零。
     * 准备样本时应初始化整条记录，随后按同一局部基函数次序写入索引和梯度。
     *
     * @par 测度与输出
     * 二维面积乘厚度后存为体积，三维直接使用单元体积。体积用于温度积分、储热量与热源功率，
     * 梯度及 Fourier 热流密度仍以局部物理坐标为基准。稳态准备路径将容量置零。
     * 体热源字段保存单元采用的合计源密度，功率计算将其乘以体积。
     */
    struct P1CellSample {
        std::uint64_t dofs_[4]; //!< 全局温度自由度索引，前 dimension_ + 1 项有效。
        double gradients_[12]; //!< 基函数 a 的坐标分量 k 位于 a * 3 + k，单位 1/m。
        unsigned dimension_; //!< 二维三角形为 2，三维四面体为 3。
        double volume_; //!< 正的物理体积，单位 m³。
        double conductivity_; //!< 各向同性热导率，单位 W/(m·K)。
        double capacity_; //!< 体热容，单位 J/(m³·K)，稳态取零。
        double source_; //!< 本单元累计体热源密度，单位 W/m³。
    };

    /**
     * @struct emberfield::thermal::P1CellValue
     * @brief 保存一个 P1 单元的温度梯度、热流密度和体积分。
     *
     * @details 温度梯度由节点温度乘对应基函数梯度后相加。P1 单元内梯度为常量，
     * 温度极值取有效节点温度的极值，积分等于这些温度的算术平均值乘单元体积。
     * 储热量由温度体积分乘该单元体热容取得。仅重建梯度的路径保留零初始化的 flux_，
     * 需要热流时由 Fourier 路径按负导热率乘梯度得到。
     */
    struct P1CellValue {
        double gradient_[3]; //!< x、y、z 温度梯度，单位 K/m。
        double flux_[3]; //!< Fourier 路径输出的 x、y、z 热流密度，单位 W/m²。
        double minimum_; //!< 局部节点最小温度，单位 K。
        double maximum_; //!< 局部节点最大温度，单位 K。
        double integral_; //!< 温度的体积分，单位 K·m³。
        double energy_; //!< 温度体积分乘体热容，单位 J。
    };

    /**
     * @struct emberfield::thermal::BoundaryPowerSample
     * @brief 按常数项与节点温度权重表示单个自然边界侧的外向功率。
     *
     * @details 已定系数样本的功率为 constant_ 加上前 count_ 个 weights_[a] 与对应全局温度
     * 的乘积之和。规定外向通量只贡献常数项。对流项的节点权重是换热系数与迹基函数的积分，
     * 常数项是对环境温度与换热系数的乘积作积分后取负。正功率表示热量离开活动域，负值表示流入。
     * 二维侧使用乘过厚度的物理面积。
     *
     * @par 系数随时间变化时的复用
     * 准备过程也可缓存单位换热系数下的迹基函数面积积分。该记录的权重单位为 m²，
     * 在每个采样时刻乘实际换热系数，并用当前环境温度或外向通量更新常数项后，再用于功率求值。
     */
    struct BoundaryPowerSample {
        std::uint64_t dofs_[3]; //!< 边界迹的全局温度自由度索引。
        double weights_[3]; //!< 各迹基函数的积分系数。已定对流系数时为 W/K，纯通量时为零。
        unsigned count_; //!< 有效迹项数，线性边为 2，线性三角形侧为 3。
        double constant_; //!< 与节点温度无关的功率项，单位 W。
    };

    /**
     * @struct emberfield::thermal::RegionStatistics
     * @brief 保存选定单元集合上的温度极值和可相加的体积积分。
     *
     * @details 最低、最高温度分别在各单元极值间取最小和最大。温度积分、储热量及物理体积逐单元相加。
     * 体积平均温度由调用方用 integral_ 除以正的 volume_ 计算，因此不同体积的单元按各自体积加权。
     * 二维的体积包含模型厚度。
     */
    struct RegionStatistics {
        double minimum_, //!< 区域最低温度，单位 K。
            maximum_, //!< 区域最高温度，单位 K。
            integral_, //!< 区域温度体积分之和，单位 K·m³。
            energy_, //!< 区域储热量之和，单位 J。
            volume_; //!< 区域各单元物理体积之和，单位 m³。
    };

    /**
     * @struct emberfield::thermal::TemperatureSample
     * @brief 保存用节点温度计算单个探针值的稀疏插值权重。
     *
     * @details 节点探针使用一个自由度和单位权重。P1 三角形或四面体探针分别用三项或四项重心权重。
     * 求值只读取前 count_ 项。主机批入口验证全局索引范围、非负有限权重及权重和，并允许权重和
     * 与 1 的绝对差至多为 std::numeric_limits<double>::epsilon() 的 128 倍。
     */
    struct TemperatureSample {
        std::uint64_t dofs_[4]; //!< 温度向量中的全局自由度索引。
        double weights_[4]; //!< 与有效索引逐项对应的无量纲权重。
        unsigned count_; //!< 有效索引及权重项数，范围为 1 到 4。
    };
} // namespace emberfield::thermal
