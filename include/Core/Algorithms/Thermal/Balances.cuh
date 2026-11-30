/**
 * @file include/Core/Algorithms/Thermal/Balances.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算热分量载荷兼容性、边界功率和区域统计。
 *
 * @details
 * 根据组装连接分量聚合载荷并检查平衡；按材料体积和边界积分累加热功率，供上层核算储能、源和外流。区域统计按批读取指定单元并汇总最低、最高、积分和能量。
 */
#pragma once
#include <Core/Algorithms/Thermal/Postprocess.cuh>
#include <Core/DataStructure/Case/Definition.cuh>
#include <Core/DataStructure/Case/Results.cuh>
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <Core/DataStructure/Thermal/ComponentCheck.cuh>
#include <Core/Operators/Vector/Iteration.cuh>


namespace emberfield::algorithms::thermal {
    /**
     * @struct emberfield::algorithms::thermal::BoundaryPowerQuadrature
     * @brief 保存一条自然边界的固定系数样本、单位样本和物理测度。
     *
     * @details fixed_ 保存指定参考时刻的物理系数，可直接用于对应功率评估。unit_ 保留仅含形函数积分的量，
     * 供时变通量或换热系数在每个时间快照重新缩放。area_ 已包含二维厚度，三维时为侧面积。
     * 三个字段来自同一侧积分表，不能跨侧组合。
     *
     * @par 使用示例
     * @code{.cpp}
     * const auto quadrature = integrateBoundaryPowerSample(dofs, weights, traceValues,
     *                                                      sectionScale, boundary, time);
     * boundarySamples.push_back(quadrature.fixed_);
     * @endcode
     */
    struct BoundaryPowerQuadrature {
        BoundaryPowerSample fixed_; //!< 按参考时刻系数积分的功率样本。
        BoundaryPowerSample unit_; //!< 仅含几何和迹基函数的单位样本。
        double area_; //!< 含截面尺度的物理侧测度。
    };

    /**
     * @brief 从一条自然边界的迹积分表生成固定和单位功率样本。
     *
     * @details 通量边界把积分权直接累加到固定常数。对流边界把 h 加权迹基函数写入
     * fixed_，把 -hT∞ 写入固定常数，同时始终生成不含物理系数的 unit_。结果可在多个
     * 时间快照中复用，时变路径只需重新缩放 unit_。
     * @param[in] dofs 侧迹的全局自由度，长度不超过固定样本容量。
     * @param[in] weights 每个积分点的物理权重。
     * @param[in] traceValues 按积分点和迹基函数排列的迹值。
     * @param[in] scale 二维截面尺度或三维单位尺度。
     * @param[in] boundary 通量或对流边界定义。
     * @param[in] time 当前采样时刻。
     * @return 同一侧的固定样本、单位样本和物理测度。
     * @pre 迹自由度数为 2 或 3，迹值数量等于积分点数乘以迹自由度数。权重、迹值和尺度
     * 来自同一侧，尺度为有限正值。边界是通量或对流，时刻在各用到的标量场求值域内。
     * @throws std::out_of_range 时间表采用 Error 策略且时刻不在定义域内。
     * @note 自由度、积分权和迹值只在调用期间借用。返回样本独立持有积分结果，有限性由评估和汇总阶段检查。
     *
     * @code{.cpp}
     * const auto sample = integrateBoundaryPowerSample(dofs, weights, traces, scale, boundary, time);
     * @endcode
     */
    BoundaryPowerQuadrature integrateBoundaryPowerSample(std::span<const std::uint64_t> dofs,
                                                         std::span<const double> weights,
                                                         std::span<const double> traceValues, double scale,
                                                         const problem::BoundaryCondition& boundary, double time);

    /**
     * @brief 在一个单元上采样并累加多个体源定义。
     *
     * @details 按 sourceRows 给出的定义顺序求值标量场，并返回该单元的体源密度合计。
     * 算法不读取几何，也不修改来源定义。二维厚度和单元测度由调用方在后续功率计算中处理。
     * @param[in] sources 算例的体源定义表。
     * @param[in] sourceRows 当前单元关联的定义下标。
     * @param[in] time 求值时刻。
     * @return 当前单元的体源密度合计。
     * @pre 关联下标均小于 sources.size()，时刻在各来源的求值域内。
     * @throws std::out_of_range 时间表采用 Error 策略且时刻不在定义域内。
     * @throws std::overflow_error 标量场插值结果非有限。
     */
    double sampleCellSource(std::span<const problem::VolumeSource> sources, std::span<const std::size_t> sourceRows,
                            double time);
    /*!
     * @brief 对已采样单元的体源密度乘体积并求和。
     * @details 依活动行顺序累加各单元功率。每个单元的 source_ 已含该单元各源的合计值。
     * 适用于后处理计划构建时保存的参考时刻样本。
     * @param[in] cells 按活动行排列的单元样本，二维体积已含厚度。
     * @return 总输入功率，单位 W。空输入返回零。
     */
    double sourcePower(std::span<const P1CellSample> cells);

    /**
     * @brief 将已解析的单元引用转换为活动空间行并累计区域测度。
     * @param[in] active 活动空间按行排列的单元引用。
     * @param[in] selected 已排序去重的区域单元引用。
     * @param[in] cells 与 active 同序的 P1 样本。
     * @param[in,out] rows 追加本次匹配的行号，按活动空间行序。
     * @return 本次匹配的单元物理测度之和，交集为空时为零。
     * @pre active 与 cells 等长，selected 已排序。仅匹配活动空间内的成员。
     */
    double selectRegionCells(std::span<const mesh::CellRef> active, std::span<const mesh::CellRef> selected,
                             std::span<const P1CellSample> cells, std::vector<std::size_t>& rows);

    /**
     * @brief 从区域归约结果读取配置指定的统计量。
     * @param[in] stats 已完成的区域统计。
     * @param[in] statistic 统计量枚举。
     * @return 最小温度、最大温度、体积平均温度或储能。
     * @throws std::invalid_argument 枚举值未知。
     * @pre 请求温度平均值时 stats.volume_ 为正。
     */
    double regionStatisticValue(const RegionStatistics& stats, problem::RegionStatistic statistic);

    using HeatBalanceOperations = operators::IterationOperations<double, std::int64_t>;
    /**
     * @brief 计算离散模型的储能、储能功率和规定温度边界反力。
     *
     * @details 使用已准备的空间矩阵和可选容量矩阵执行设备向量运算。初态只计算储能。
     * 瞬态非初态根据前一步温度和 dt 计算储能功率，并将储能项加入空间残差，最后在约束自由度上
     * 归约得到规定温度边界的外流功率。矩阵操作由调用方借用，算法不创建长期计划。
     * @param[in] spatial 空间矩阵运算，初态仍可为空。
     * @param[in] capacity 容量矩阵运算，稳态可为空。
     * @param[in] temperature 当前温度。
     * @param[in] load 当前全局载荷。
     * @param[in] previous 上一接受温度，稳态和初态为空。
     * @param[in] dt 当前瞬态步长，稳态和初态为空。
     * @param[in] initial 是否只计算初态储能。
     * @param[in] constrainedDofs 规定温度自由度。
     * @param[in,out] report 写入能量和边界反力字段。
     * @pre 非初态须提供 spatial。非初态传入 previous 时须同时提供 capacity 和正且有限的 dt。
     * 所有向量使用同一设备上的全局存储，形状与绑定矩阵匹配，约束索引有效。
     * @throws std::invalid_argument 运算层拒绝不匹配的向量或设备。
     * @throws std::overflow_error 设备规约结果非有限。
     */
    void evaluateDiscretePower(HeatBalanceOperations* spatial, HeatBalanceOperations* capacity,
                               const Vector<double>& temperature, const Vector<double>& load,
                               const Vector<double>* previous, std::optional<double> dt, bool initial,
                               std::span<const std::uint64_t> constrainedDofs, problem::HeatBalanceReport& report);

    /*!
     * @brief 按连通分量汇总热载荷并判定兼容性。
     *
     * @details
     * 先重置每个分量的报告，按自由度标签计数，将约束和正对流标为锚点。然后以 long double
     * 分别累加带符号载荷和绝对值载荷，比较 abs(netLoad) 与 absolute + relative*absoluteLoad。
     *
     * 容量标志由调用者在热模型语义已经确定后传入。即使某分量未锚定，报告也区分载荷是否在容差内，供稳态工厂判断温度不唯一或方程不相容。
     * @param[in] labels 每个自由度对应的分量编号。
     * @param[in] dirichletDofs 被规定温度覆盖的全局自由度。
     * @param[in] convectionComponents 每个分量一个字节，非零表示有正对流。
     * @param[in] load 与 labels 同序的主机载荷，单位 W。
     * @param[in] hasCapacity 是否有可用于瞬态锚定的容量。
     * @param[in] relative 有限且非负的相对容差。
     * @param[in] absolute 有限且非负的绝对功率容差，单位 W。
     * @param[out] components 按分量编号写入的报告数组。
     * @pre 各数组来自同一符号计划，索引落在对应数组内。
     * @note 本函数无返回值。
     * @throws std::overflow_error 分量的代数和或绝对载荷和为非有限值。
     *
     * @code{.cpp}
     * checkComponents(labels, fixedDofs, convectionFlags, load, transient, rtol, atol, components);
     * @endcode
     */
    void checkComponents(std::span<const std::size_t> labels, std::span<const std::uint64_t> dirichletDofs,
                         std::span<const unsigned char> convectionComponents, std::span<const double> load,
                         bool hasCapacity, double relative, double absolute,
                         std::span<problem::ComponentCheck> components);

    /*!
     * @brief 按单元体积积算时变体源的总功率。
     *
     * @details
     * 按活动单元顺序遍历压缩关联，逐项以源值乘单元物理测度并累加。同一单元可以绑定多个源，保留来源次序。
     *
     * 该算法读主机上的当前时刻样本。二维模型传入的测度已经包含厚度，返回累计功率供热平衡进一步检查。
     * @param[in] cells 与源关联行同序的单元样本。
     * @param[in] offsets 每行到索引数组的起止偏移。
     * @param[in] indices 同序的源定义下标。
     * @param[in] sources 各源在当前时刻的体功率密度。
     * @pre 偏移和索引有效，源值与几何使用统一的 SI 单位。
     * @return 总输入功率，单位 W。
     *
     * @code{.cpp}
     * const auto sourceW = sourcePower(cells, offsets, indices, values);
     * @endcode
     */
    double sourcePower(std::span<const P1CellSample> cells, std::span<const std::size_t> offsets,
                       std::span<const std::size_t> indices, std::span<const double> sources);

    /*!
     * @brief 按边界定义积分所有自然侧项的外向功率。
     *
     * @details
     * 以给定批大小遍历侧样本。静态路径直接使用固定样本；时变路径从单位样本恢复形状，再代入通量或换热系数与环境温度。对流积分表达
     * h(T-T∞)， 规定向外通量直接乘侧测度。
     *
     * 每批使用设备积分，再在主机按边界定义下标归并功率。结果保持定义顺序，没有参与自然侧积分的定义位置为零。
     * @param[in] boundaries 算例边界定义数组。
     * @param[in] fixed 静态自然侧样本。
     * @param[in] unit 时变重建前的单位侧样本。
     * @param[in] definitions 每个样本的边界定义下标。
     * @param[in] areas 包含适用厚度的物理侧测度。
     * @param[in] primary 各定义的当前通量或换热系数，空表示静态。
     * @param[in] ambient 同序的环境温度，单位 K。
     * @param[in] temperature 设备温度向量。
     * @param[in] batchSize 正的批次上限。
     * @pre 采样数组、温度和定义来自同一准备计划。
     * @return 与定义数组等长的外向功率，单位 W。
     *
     * @code{.cpp}
     * const auto powers =
     *     boundaryPowers(boundaries, fixed, unit, ids, areas, hOrFlux, ambient, temperature, batchSize);
     * @endcode
     */
    std::vector<double> boundaryPowers(std::span<const problem::BoundaryCondition> boundaries,
                                       std::span<const BoundaryPowerSample> fixed,
                                       std::span<const BoundaryPowerSample> unit,
                                       std::span<const std::size_t> definitions, std::span<const double> areas,
                                       std::span<const double> primary, std::span<const double> ambient,
                                       const Vector<double>& temperature, std::size_t batchSize);

    /*!
     * @brief 汇总分边界功率并判定本步热平衡。
     *
     * @details
     * 先区分通量外流及对流外流，为每个自然边界生成明细。初态尚未求解本步，保留上层已经填写的状态并省略误差判定。其余阶段将储能变化、
     * 自然外流和规定温度反力减去体源，得到功率误差。
     *
     * 容差为绝对功率容差与相对容差乘各项最大绝对功率之和。当误差在容差内时写入 passed，否则写入 warning。
     * @param[in] boundaries 按定义顺序排列的边界。
     * @param[in] powers 与边界对应的积分外流。
     * @param[in] options 热平衡容差选项。
     * @param[in] initial 是否只报告初态。
     * @param[in,out] e 已填体源功率的报告，非初态还需已填储能功率和规定温度外流。
     * @pre 报告的可选功率字段按 initial 的约定预先赋值。
     * @note 本函数无返回值。
     * @throws std::overflow_error 汇总功率、误差或容差出现非有限值。
     *
     * @code{.cpp}
     * completeHeatBalance(boundaries, powers, options, initial, report);
     * @endcode
     */
    void completeHeatBalance(std::span<const problem::BoundaryCondition> boundaries, std::span<const double> powers,
                             const problem::EnergyOptions& options, bool initial, problem::HeatBalanceReport& e);

    /*!
     * @brief 分批汇总指定 P1 单元区域的温度与储热量。
     *
     * @details
     * 先按给定行取出几何和体积，再用设备操作评估单元值和该批空间统计。逐批合并最小值、最大值、温度积分、储热量及体积。随后可用
     * regionStatisticValue 取得体积平均温度。
     *
     * 该入口支持离散的单元行集合，批大小限制单次工作的临时存储。样本和温度的合法性由局部评估检查。
     * @param[in] cells 按空间活动行保存的全部 P1 样本。
     * @param[in] rows 要参与积分的有效行号。
     * @param[in] temperature 整个有限元空间的设备温度向量。
     * @param[in] batchSize 正的批次上限。
     * @pre rows 为已解析的非空区域，且行号有效。
     * @return 区域极值、温度积分、能量和总体积。
     *
     * @code{.cpp}
     * const auto statistics = reduceSelectedRegion(cells, selectedRows, temperature, batchSize);
     * @endcode
     */
    RegionStatistics reduceSelectedRegion(std::span<const P1CellSample> cells, std::span<const std::size_t> rows,
                                          const Vector<double>& temperature, std::size_t batchSize);

} // namespace emberfield::algorithms::thermal
