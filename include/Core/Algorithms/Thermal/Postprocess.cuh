/**
 * @file include/Core/Algorithms/Thermal/Postprocess.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算温度梯度、热流、插值和功率规约。
 *
 * @details 算法校验样本并组织设备原语，按应用场景返回主机结果或写入调用方传入的设备工作区。设备规约可直接消费 P1
 * 中间值，减少逐单元结果下载。
 */
#pragma once
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <span>
#include <vector>

namespace emberfield::algorithms::thermal {
    using emberfield::thermal::BoundaryPowerSample;
    using emberfield::thermal::P1CellSample;
    using emberfield::thermal::P1CellValue;
    using emberfield::thermal::RegionStatistics;
    using emberfield::thermal::TemperatureSample;

    namespace postprocess_detail {
        /*!
         * @brief 检查最近的 CUDA 启动状态并同步当前设备。
         * @throws CudaError 内核启动或设备同步失败。
         */
        void sync();
        /*!
         * @brief 检查标量有限性。
         * @param[in] value 待检查的标量。
         * @return 原标量。
         * @throws std::overflow_error 标量为无穷或 NaN。
         */
        double finite(double value);
        /*!
         * @brief 验证向量使用当前 CUDA 设备上的全局存储。
         * @param[in] x 待验证的向量。
         * @throws std::invalid_argument 存储类型或设备编号不匹配。
         * @throws CudaError 无法查询当前设备。
         */
        void device(const Vector<double>& x);
    } // namespace postprocess_detail

    /*!
     * @brief 由节点温度重建一批线性单纯形单元场。
     *
     * @details
     * 先检查温度向量为当前设备全局存储，并验证每个单元的维数为 2 或
     * 3、物理体积正且有限、活动自由度不越界、梯度表有限。上传单元样本，使用设备原语读取 d+1
     * 个节点温度并结合物理基函数梯度重建常梯度。
     *
     * 单元结果包含节点温度极值、单元温度积分、储热量以及三分量梯度。同步后下载全部结果，逐项检查有限性。输入几何及节点温度保持只读；每批临时开销随单元数线性增长，空批次仍检查温度设备归属。
     *
     * @par 线性单纯形温度重建
     * 二维三角形使用三个节点，三维四面体使用四个节点。每个节点具有常值物理形函数梯度，
     * 样本按每个局部节点三个坐标分量存储。设备计算 grad(T)=Σ_a T_a*grad(N_a)。
     * 线性形函数在单纯形上的积分均为 V/(d+1)，故单元积分为
     * I_T=Σ_a T_a*V/(d+1)，单元储能为 I_T*capacity。
     * 单元极值通过节点温度 min/max 获得，因为 P1 仿射温度场在单纯形内的极值位于顶点。
     * 这里的 V 是物理体积，二维已含厚度。
     *
     * @par 主机与设备数据流
     * 通过主机样本检查后，分配本次 input 和 output 缓冲并上传几何描述。
     * 矩阵求解产生的全局温度留在设备，梯度原语直接根据样本自由度读取。
     * 同步后下载逐单元 P1CellValue，依次验证极值、积分、储能及三个梯度分量。
     * 调用期间的资源由临时 RAII 缓冲管理，返回主机 vector 可独立于这些缓冲使用。
     * 若上层只需要区域总量，可复用设备样本并通过 evaluateP1Device 与 reduceP1Device 组合。
     *
     * @param[in] cells 按结果顺序排列的主机单元几何与自由度采样。
     * @param[in] t 与单元编号布局一致的设备节点温度。
     * @return 每个单元对应一个主机结果，空批次返回空序列。
     * @throws std::invalid_argument 单元维度、体积、自由度或温度存储非法。
     * @throws std::overflow_error 数值非有限。
     *
     * @code{.cpp}
     * auto values = evaluateP1Gradient(cells, temperature);
     * @endcode
     */
    std::vector<P1CellValue> evaluateP1Gradient(std::span<const P1CellSample> cells, const Vector<double>& t);
    /*!
     * @brief 用各向同性 Fourier 定律计算单元热流密度。
     *
     * @details
     * 要求每个温度梯度对应一个严格正且有限的导热系数。将梯度和系数上传后，对每个梯度的三个分量统一乘以负导热系数。
     *
     * 结果按输入序返回主机，表示单位面积的热流密度。温度梯度以 K/m、导热系数以 W/(m·K) 表示时，输出单位为 W/m²。
     *
     * 每个样本输出
     * q_i=-k_i*grad(T_i)，包括三个坐标分量。中间向量和系数在本次调用中上传，结果同步后下载。非有限梯度、系数或输出抛
     * overflow_error，有限但非正的导热系数抛 invalid_argument。
     *
     * @param[in] g 主机上的三分量物理温度梯度。
     * @param[in] k 每个梯度对应的主机导热系数。
     * @return 同序的三分量热流密度，空输入返回空序列。
     * @throws std::invalid_argument 梯度与系数数组长度不同，或系数不为正。
     * @throws std::overflow_error 输入或结果非有限。
     *
     * @code{.cpp}
     * auto fluxes = applyFourierLaw(gradients, conductivity);
     * @endcode
     */
    std::vector<std::array<double, 3>> applyFourierLaw(std::span<const std::array<double, 3>> g,
                                                       std::span<const double> k);
    /*!
     * @brief 计算各侧的线性边界功率。
     *
     * @details 每个边界样本给出常数项及最多三个节点温度的权重。设备在对应节点取值，累加加权温度后加上常数。
     *
     * 调用者负责在建立样本时包含边界测度、系数和所需的符号约定。该入口验证节点索引与权重并将逐侧结果回读至主机。
     *
     * 当节点数为零或所有权重为零时，样本仍可通过常数项表示规定热流。每侧最多使用三个节点，样本上传后逐侧计算并回读一个功率，结果取决于准备样本时使用的向外符号、厚度和面积。
     *
     * @param[in] s 按输出顺序排列的主机边界样本。
     * @param[in] t 与边界节点自由度布局相符的设备节点温度。
     * @return 每个样本对应一个功率值。
     * @throws std::invalid_argument 采样节点数、自由度或温度存储非法。
     * @throws std::overflow_error 样本或结果非有限。
     *
     * @code{.cpp}
     * auto power = integrateBoundaryPowerBatch(samples, temperature);
     * @endcode
     */
    std::vector<double> integrateBoundaryPowerBatch(std::span<const BoundaryPowerSample> s, const Vector<double>& t);
    /*!
     * @brief 对设备向量的全部或指定分量求和。
     *
     * @details
     * 若选择表非空，首先核对每个索引范围，重复索引在结果中按出现次数计入。随后使用两级设备规约，先产生各块小计，再收敛到一个总和。
     *
     * 仅将总和回读至主机。该接口可用于累加热量分量，所选索引由调用者提供。
     *
     * 第一层最多使用 256
     * 个块，第二层将块小计归并为单个总和。选择表在调用期间上传，整场求和直接读取连续向量。同步后仅下载一个标量并检查有限性，选取序列的排列可能影响浮点相加的舍入。
     *
     * @param[in] x 设备上的输入向量。
     * @param[in] selected 主机索引序列，空序列表示全向量。
     * @return 有限的主机和，空输入时为零。
     * @throws std::invalid_argument 索引越界或设备不相容。
     * @throws std::overflow_error 归约和非有限。
     *
     * @code{.cpp}
     * auto sum = sumValues(vector, selected);
     * @endcode
     */
    double sumValues(const Vector<double>& x, std::span<const std::uint64_t> selected);
    /*!
     * @brief 归约主机单元结果与体积，得到区域热统计。
     *
     * @details
     * 要求输入为非空等长序列，体积严格为正，温度统计以及积分与储热量应有限。设备算子取全区域温度最小值和最大值，并对体积、温度积分和储热量分别求和。
     *
     * 返回区域统计结构。调用者可以用温度积分除以总体积得到体积加权平均温度。
     *
     * 单元结果和体积先经过主机验证再上传，设备规约按单元取极值及总和，回读一个结构。统计量中的积分单位为
     * K·m³，能量单位为 J，二维体积使用已计入厚度的测度。归约按有限元采样结果工作，不负责选择区域。
     *
     * @param[in] values 按活动单元排列的主机温度与能量统计。
     * @param[in] volumes 与各单元一一对应的有效物理体积。
     * @return 区域最值、积分、储热量与总体积。
     * @throws std::invalid_argument 区域为空、数组不等长或体积不为正。
     * @throws std::overflow_error 输入或归约和非有限。
     *
     * @code{.cpp}
     * const auto region = reduceRegion(values, volumes);
     * const auto mean = region.integral_ / region.volume_;
     * @endcode
     */
    RegionStatistics reduceRegion(std::span<const P1CellValue> values, std::span<const double> volumes);
    /*!
     * @brief 根据已定位的插值样本计算测点温度。
     *
     * @details
     * 检查温度位于当前设备。逐样本校验 1 至 4 个自由度、有效节点索引、非负有限权重，并要求权重和与 1 的距离不超过 128
     * 倍 double epsilon。随后上传样本，设备计算 T_p=Σ_a w_a*T[dof_a]。
     *
     * 结果顺序与样本一致，单位
     * K。该过程消费已经完成几何定位的权重，每个测点只读至多四项温度，计算与临时存储均随样本数线性增长。同步后下载并检查有限性，空批次返回空数组。
     *
     * @param[in] samples 带自由度和插值权重的主机采样序列。
     * @param[in] temperature 与样本布局匹配的设备节点温度。
     * @return 每个采样位置对应一个主机温度值。
     * @throws std::invalid_argument 采样布局、权重或温度存储非法。
     * @throws std::overflow_error 插值计算结果非有限。
     *
     * @code{.cpp}
     * auto temperatures = interpolateTemperature(samples, temperature);
     * @endcode
     */
    std::vector<double> interpolateTemperature(std::span<const TemperatureSample> samples,
                                               const Vector<double>& temperature);

    /*!
     * @brief 在借用的设备工作区内重建 P1 单元场。
     *
     * @details 复用调用方已上传的几何样本和设备输出，适合逐快照处理。
     *
     * @par 设备驻留调用路径
     * input 含各单元的体积、温度自由度、物理梯度、体积热容和热导率。
     * 梯度操作对每个单元计算温度极值、温度积分、储能和三分量梯度，
     * 并把结果存入 values。随后设备检查读取这些单元结果与输入样本，
     * flux 为 true 时计算 Fourier 热流，写入 values 的热流字段并检查其有限性。
     * 这条路径允许准备阶段上传的单元采样数据在多个时间快照中重复使用。
     *
     * @par 状态管理与完成条件
     * 入口先用 cudaMemset 重置状态字，再在默认执行序列上提交梯度计算和检查。
     * 同步检查最近启动及设备执行状态后，将一个整数状态复制回主机。
     * 状态非零时抛出 overflow_error，全部 values 仍由调用者拥有，可能已更新。
     * 正常返回后可以直接把这些设备结果交给区域归约，减少与逐单元输出数量成比例的下载。
     *
     * @param[in] input 已验证的设备单元采样数组。
     * @param[in] count 要处理的单元数。
     * @param[in] temperature 设备节点温度数组。
     * @param[in] flux 是否填入并验证 Fourier 热流。
     * @param[out] values 至少容纳 count 项的设备结果空间。
     * @param[in,out] status 独占的可写设备状态字，入口负责清零。
     * @pre 输入采样的自由度均可在温度数组访问，所有设备缓冲区属于当前设备。
     * @throws CudaError 计算或状态回读失败。
     * @throws std::overflow_error 结果含非有限值。
     *
     * @code{.cpp}
     * evaluateP1Device(input, count, temperature, true, values, status);
     * @endcode
     */
    void evaluateP1Device(const P1CellSample* input, std::size_t count, const double* temperature, bool flux,
                          P1CellValue* values, int* status);
    /*!
     * @brief 从设备单元数据归约区域温度和能量。
     *
     * @details
     * 在已有设备输出上进行区域归约，输入几何提供各单元的体积。设备工作区只接收一个区域统计结构，整个单元值数组无需复制回主机。
     *
     * 同步回读该结构并检查各统计量有限后返回。该入口可用在批次间汇总之前，为每批取得最值、总温度积分、储热量与总体积。
     *
     * 可在 evaluateP1Device 成功后直接消费驻留结果。区域体积从 input 读取，极值、积分和能量从 values 读取，向
     * statistics 写入单个结构并回读其五个字段。跨批的极值与总量仍由调用方合并。
     *
     * @par 归约量与统计解释
     * 设备规约读取每个单元的 minimum_、maximum_、integral_、energy_，并从几何采样读取 volume_。
     * 区域最值分别来自单元最小值的最小值及单元最大值的最大值。
     * 积分、储能及体积分别对参与归约的单元求和，得到适用于跨批累加的统计结构。
     * 平均温度由最终的区域 integral_/volume_ 计算，要求总物理体积为正。
     * 同步后只下载一个 RegionStatistics，检查其五个字段有限。
     * 调用方可重复使用同一 statistics 缓冲完成顺序批次，前一批的主机结果需要在覆盖前保留。
     *
     * @param[in] values 设备端 P1 单元结果。
     * @param[in] input 与值一一对应的设备单元采样，用于读取体积。
     * @param[in] count 参与归约的单元数。
     * @param[out] statistics 至少容纳一个统计结构的设备空间。
     * @return 在主机上可读的本批区域统计。
     * @pre 所有设备缓冲区属于当前设备，输入范围相容且非空。
     * @throws CudaError 设备计算或结果回读失败。
     * @throws std::overflow_error 区域统计包含非有限值。
     *
     * @code{.cpp}
     * auto region = reduceP1Device(values, cells, count, scratch);
     * @endcode
     */
    RegionStatistics reduceP1Device(const P1CellValue* values, const P1CellSample* input, std::size_t count,
                                    RegionStatistics* statistics);
} // namespace emberfield::algorithms::thermal
