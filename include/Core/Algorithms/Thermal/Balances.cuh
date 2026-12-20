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
     * 固定样本与单位样本都保存独立的局部节点编号，不借用积分数组。
     * 自然边界系数随时间变化时，调用方可复用单位样本的几何积分并重新缩放。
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

    /*!
     * @brief 从一条自然边界的迹积分表生成固定和单位功率样本。
     *
     * @details 通量边界把积分权直接累加到固定常数。对流边界把 h 加权迹基函数写入
     * fixed_，把 -hT∞ 写入固定常数，同时始终生成不含物理系数的 unit_。结果可在多个
     * 时间快照中复用，时变路径只需重新缩放 unit_。
     *
     * 每个点先以 w=scale*weights[q] 累加物理面积，并向 unit_ 写入 w*N_a。通量样本仅保留 q_out*A
     * 常数项，对流固定样本保留 h
     * 加权的迹积分和负的环境项。二者可通过同一个线性表达式对温度场求外向功率。计算量为积分点数乘迹自由度数。
     *
     * @par 预积分形式
     * 记 A 为物理侧测度，I_a 为迹形函数的积分。令每点有效权重为 s*w_q，
     * 则 A 为所有有效权重之和，I_a 为各点有效权重乘 N_a 的和。
     * 由这两个几何量建立线性功率表达 P(T)=c+Σ_a w_a*T[dof_a]。
     *
     * @par 不同边界的固定项
     * 规定热流 q_out 在该侧取统一采样值，固定样本中 c=A*q_out，温度权重均为零。
     * 对流边界在参考时刻采样 h 和 T∞，固定常数为 -A*h*T∞，每个温度权重为 h*I_a。
     * 单位样本始终保存 I_a，常数保持零。有限元温度场变化时只需取节点值计算功率，
     * 边界系数变化时可从单位样本重建上述常数及权重。
     *
     * @par 存储约束
     * 两个样本的 count_ 和 dofs_ 必须一致。调用者提供的迹自由度数不能超过成员数组容量，
     * 函数内部直接复制，下层功率评估会验证索引和有限性。
     *
     * @param[in] dofs 侧迹的全局自由度，长度不超过固定样本容量。
     * @param[in] weights 每个积分点的物理权重。
     * @param[in] traceValues 按积分点和迹基函数排列的迹值。
     * @param[in] scale 二维截面尺度或三维单位尺度。
     * @param[in] boundary 通量或对流边界定义。
     * @param[in] time 当前采样时刻。
     * @return 同一侧的固定样本、单位样本和物理测度。
     * @pre 迹自由度数为 2 或 3，迹值数量等于积分点数乘以迹自由度数。权重、迹值和尺度
     * 来自同一侧，尺度为有限正值。边界是通量或对流，取样时刻有限。
     * @throws std::invalid_argument 取样时刻或直接给定的常量非有限。
     * @throws std::domain_error 时间表达式求值失败。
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

    /*!
     * @brief 在一个单元上采样并累加多个体源定义。
     *
     * @details 按 sourceRows 给出的定义顺序求值标量场，并返回该单元的体源密度合计。
     * 算法不读取几何，也不修改来源定义。二维厚度和单元测度由调用方在后续功率计算中处理。
     *
     * 同时绑定到一个单元的源按给定次序相加，空关联返回零。该累加本身不另行检查有限性；若结果要进入功率报告，由汇总阶段检查合计。计算量随该单元的源关联数线性增长。
     *
     * @param[in] sources 算例的体源定义表。
     * @param[in] sourceRows 当前单元关联的定义下标。
     * @param[in] time 求值时刻。
     * @return 当前单元的体源密度合计。
     * @pre 关联下标均小于 sources.size()，取样时刻有限。
     * @throws std::invalid_argument 需要求值的时刻或直接给定的常量非有限。
     * @throws std::domain_error 时间表达式求值失败。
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

    /*!
     * @brief 将已解析的单元引用转换为活动空间行并累计区域测度。
     *
     * 逐活动行在 selected 中二分查找。命中时追加活动行号并累加该行物理体积，因此结果沿用活动空间顺序，已有 rows
     * 内容保留且不计入本次体积。M 个活动行和 S 个选择项的最坏查找成本为 O(M log(S+1))。
     *
     * @param[in] active 活动空间按行排列的单元引用。
     * @param[in] selected 已排序去重的区域单元引用。
     * @param[in] cells 与 active 同序的 P1 样本。
     * @param[in,out] rows 追加本次匹配的行号，按活动空间行序。
     * @return 本次匹配的单元物理测度之和，交集为空时为零。
     * @pre active 与 cells 等长，selected 已排序。仅匹配活动空间内的成员。
     */
    double selectRegionCells(std::span<const mesh::CellRef> active, std::span<const mesh::CellRef> selected,
                             std::span<const P1CellSample> cells, std::vector<std::size_t>& rows);

    /*!
     * @brief 从区域归约结果读取配置指定的统计量。
     * @param[in] stats 已完成的区域统计。
     * @param[in] statistic 统计量枚举。
     * @return 最小温度、最大温度、体积平均温度或储能。
     * @throws std::invalid_argument 枚举值未知。
     * @pre 请求温度平均值时 stats.volume_ 为正。
     */
    double regionStatisticValue(const RegionStatistics& stats, problem::RegionStatistic statistic);

    using HeatBalanceOperations = operators::IterationOperations<double, std::int64_t>;
    /*!
     * @brief 从未消元离散热方程评估储能、储能功率与温度反力。
     *
     * @details
     * 容量运算存在时，计算 E=1ᵀMT，将其写入 storedEnergyJ_。
     * 初态到此结束。
     * 其余状态构造残差 r=KT-f，并先将 storagePowerW_ 设为零。
     * 若存在上一接受温度，则计算 ΔT=T-T_old、p=MΔT，储能功率为 1ᵀp/dt，并把 p/dt 加入残差。
     *
     * 规定温度外流定义为约束分量残差和的负值，无约束时为零。由此确定的符号与自然边界外流相同。计算使用未消元空间矩阵和未缩放容量矩阵，临时设备向量由入口持有，矩阵运算计划由调用方复用。异常可能使报告部分字段已更新。
     *
     * @par 离散储能定义
     * 令 T 为当前解、M 为未缩放的一致容量矩阵、1 为全一向量。
     * 设备乘法先生成 MT，再调用 sumValues 归约 E=1ᵀMT。
     * 对具有常值单元体积热容的线性有限元，这对应体积积分 ∫c*T dV。
     * 若容量指针为空，storedEnergyJ_ 保留进入时的状态。
     * initial 为 true 时直接返回，因此初态没有本步储能功率和规定温度反力计算。
     *
     * @par 稳态与瞬态残差的构造
     * 1. 非初态分配临时残差，使用 spatial 计算 KT，再减去当前总载荷 f。
     * 2. 若 previous 为空，以零作为储能功率，并使用上述空间残差。
     * 3. 若 previous 存在，从当前温度复制 change，借用向量原语计算 T-T_old。
     *    使用容量矩阵得到 p=M*change，再以 sumValues(p,{})/dt 形成储能功率。
     *    将 p/dt 加入空间残差，形成包含时间离散项的完整残差。
     * 4. 对规定温度自由度集合 D 求残差和并取负号，写入 dirichletOutW_。
     *    D 为空时直接写零，避免 sumValues 的空索引表示全向量这一约定。
     *
     * @par 反力与符号
     * 规定温度消元把原行替换为单位方程，求解该系统得到的约束行残差无法表示热交换。
     * 本入口通过原始方程恢复维持节点温度所需的反力，正外流表示能量离开活动域。
     * 自由行残差反映线性求解误差，完整功率判据由 completeHeatBalance 汇总。
     * 若有容量，储能需一次 SpMV 和一次规约。瞬态非初态另需空间及容量 SpMV 各一次，
     * 外加向量更新与全场、指定节点的规约。各临时向量的空间随自由度数线性增长。
     *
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
     *
     * @code{.cpp}
     * // spatial 和 capacity 已绑定未消元空间矩阵与原始容量矩阵。
     * // temperature、load、previous 为同一有限元空间的设备向量。
     * problem::HeatBalanceReport report{};
     * evaluateDiscretePower(&spatial, &capacity, temperature, load, &previous,
     *                       dt, false, constrainedDofs, report);
     * // 后续填入体源功率与自然边界功率，再执行 completeHeatBalance。
     * @endcode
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
     *
     * @par 分量报告的建立
     * 1. 按 components 下标逐项清零，写入分量编号和 convectionComponents 的正对流标记。
     * 2. 遍历 labels，对每个自由度所属分量增加 dofCount_。
     * 3. 遍历 dirichletDofs，通过 labels 查到每个约束覆盖的分量，设置 hasDirichlet_。
     * 4. 遍历全局载荷，以 long double 分别累加分量净载荷 L_c=Σ_i f_i 和绝对载荷
     *    S_c=Σ_i |f_i|，其中 i 属于对应连通分量。
     * 5. 对每个分量写入 hasCapacity_，检查两个累加量有限，再比较
     *    |L_c| <= absolute + relative*S_c，得到 loadCompatible_。
     *
     * @par 数学意义与调用边界
     * 对于没有规定温度和正对流的稳态连通分量，常温平移方向可能属于空间矩阵零空间，
     * 载荷兼容性反映右端在此方向的代数和是否足够接近零。
     * 绝对载荷和用作相对判据的尺度，使大量正负项抵消后的净载荷能够相对于原始载荷幅度评估。
     * 例如 +100 W 与 -100 W 的净载荷为零，绝对载荷和为 200 W。
     * 即使载荷兼容，缺少温度锚点时稳态温度仍可能不唯一。
     * 瞬态容量标志与约束、对流标志独立保存，上层据此选择适用的系统检查。
     * 算法遍历既有标签，不构造连通图。设 N 为自由度数、D 为约束数、C 为分量数，
     * 总时间为 O(N+D+C)，除调用方报告外仅使用标量临时量。
     *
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
     *
     * 批大小在存在侧样本时必须为正。
     * fixed 的长度决定遍历范围，definitions 与每侧样本一一对应。
     * 动态路径要求 unit 和 areas 覆盖同一范围，primary 和 ambient 可按定义下标访问。
     * 每批会暂存主机样本，调用设备积分后按相同顺序累加回主机；汇总的有限性由 completeHeatBalance 检查。
     *
     * @par 批次内的功率重建
     * 1. 创建与 boundaries 等长且初始为零的总功率数组。每轮从 fixed 的剩余范围取
     *    min(batchSize, remaining) 个侧样本并复制到本次主机临时数组。
     * 2. primary 为空时保留固定样本，其物理系数由准备阶段在参考时刻采样。
     *    primary 非空时，根据 definitions 查找每侧所对应的定义，并从 unit 复制几何积分。
     *    对规定热流清零温度权重，常数写为 A*q_out；对对流将积分权重乘 h，
     *    常数写为 -A*h*T∞。该过程不会改动原始 fixed 或 unit。
     * 3. integrateBoundaryPowerBatch 上传本批重建样本、读取设备温度并返回逐侧功率。
     * 4. 按固定样本顺序将逐侧功率加到对应定义的累计值，再推进批次起点。
     *
     * @par 返回值与规模
     * 同一边界定义可以覆盖多个侧，其输出位置保存所有这些侧的外向功率之和。
     * 规定温度边界由离散反力路径处理，没有自然侧样本的定义保持为零。
     * 总计算与自然侧样本数量线性相关，每批临时主机及设备存储受 batchSize 控制，
     * 返回数组尺寸由定义数决定。设备评估异常直接传播，主机累计结果在函数局部持有。
     *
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
     * @brief 汇总自然边界明细并检查离散热功率守恒。
     *
     * @details
     * 重置通量外流和对流外流合计，逐定义读取
     * powers，跳过规定温度类型并追加自然边界报告。检查体源和两类自然外流总量有限。初态只报告已知功率，不执行本步平衡判定。
     *
     * 非初态追加规定温度外流明细，计算 error=storage+flux+convection+dirichlet-source。
     * 容差为 absoluteToleranceW 加 relativeTolerance 乘这五项绝对值的最大值。
     * 误差及容差有限时，abs(error)<=tolerance 写 passed，否则写 warning。
     * 报告明细使用追加语义，调用方使用新报告或预先清空明细。
     *
     * @par 报告组成
     * 体源功率为正时表示输入热量。自然边界的正通量、正对流功率以及正规定温度反力
     * 均表示热量离开活动域。储能功率为正表示模型的总储能增加。
     * 函数将所有通量定义的功率汇入 prescribedFluxOutW_，所有对流定义汇入 convectionOutW_，
     * 同时为每个自然边界追加带原定义标识与边界类型的明细。
     * 规定温度输入可以有多个来源，统一反力明细在非初态以空标识和 temperature 类型追加。
     *
     * @par 功率误差与判据
     * 设 S、Q_f、Q_h、Q_D、P 分别为储能功率、通量外流、对流外流、规定温度外流及体源输入。
     * 误差为 S+Q_f+Q_h+Q_D-P，保持符号以便定位净能量偏差。
     * 尺度取 max(|S|,|Q_f|,|Q_h|,|Q_D|,|P|)，与绝对容差及相对容差共同形成阈值。
     * 当所有功率项均为零时，仅剩绝对容差。绝对误差等于阈值时也通过。
     * 未通过的有限误差写入 warning，由上层选择怎样处理。
     * 初态跳过这一计算，保留调用者已设置的状态、误差和容差字段。
     * 本入口的复杂度随边界定义数量线性增长，异常可发生在明细追加之后。
     *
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
     *
     * 按批从 cells 复制 rows 指定的样本和体积。每批先重建 P1
     * 场并下载逐单元统计，再调用区域规约。跨批取最小和最大的温度并累加积分、能量和体积，重复行会重复计入求和。平均温度在完成跨批合并后用总积分除以总体积。临时数组随批大小增长，调用者保证选区非空。
     *
     * @par 分批归约顺序
     * 首先使用正无穷、负无穷分别初始化区域最小值和最大值，积分量、能量及体积置零。
     * 每次取一批 rows，通过活动行号收集 P1 单元样本和对应体积。
     * evaluateP1Gradient 根据当前设备节点温度取得单元统计，
     * reduceRegion 再规约这些主机统计和体积为一份批次结果。
     * 更新总结构时，对极值取 min/max，对积分、能量、体积做加法。
     * 最后返回完整区域统计，保持区域温度平均值所需的积分和测度。
     *
     * @par 平均值及边界情况
     * 对 P1 单纯形，单元温度积分等于单元体积乘节点温度的算术平均值。
     * 因此区域平均温度必须用全区域温度积分除以全区域物理体积，不能直接平均各批平均值。
     * rows 的顺序确定批次组成及累加顺序。重复行会重复贡献积分量，调用方负责集合去重。
     * 若传入空行序列，循环会保留初始化值，所以公开调用应保证区域非空。
     * 批大小为零且有剩余单元时无法推进，调用者必须保证其为正。
     *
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
