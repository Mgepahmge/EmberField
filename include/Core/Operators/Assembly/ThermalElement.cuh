/**
 * @file include/Core/Operators/Assembly/ThermalElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动热有限元积分及局部载荷加法 kernel。
 *
 * @details
 * 原语借用已经对齐的设备表、系数和输出数组，按批次大小分配启动网格。数值错误按实体写入状态，调用方在读取前负责同步。
 * 变物性批次直接借用设备物性样本，并在返回前同步默认流。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/MaterialElement.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>

namespace emberfield::operators::element {
    using namespace thermal;
    /*!
     * @brief 在设备积分表上提交一个均质热积分批次。
     *
     * @details 执行调用者已准备的设备批次或数据分组。
     *
     * @par 批次与布局
     * 同批实体共用局部自由度数 n、积分点数 qCount 和物理维数 d。权重及系数按 e*qCount+q
     * 排列，基值再按局部自由度展开，梯度在每个基值位置后保存 d 个分量。每实体矩阵占 n*n 个连续行主序元素，载荷占 n
     * 个连续元素。截面尺度每实体一项。
     *
     * @par 运算选择与完成条件
     * op 为 0、1、2、3、4
     * 时分别计算导热矩阵、容量矩阵、体源载荷、外向通量载荷和对流矩阵及环境载荷。上层按运算准备所需设备表及输出。非空批仅向默认流提交一次启动，每块
     * 128 线程，网格最多 65535 块。n 的上限来自每实体局部数组容量。 每实体状态由核覆盖，0 表示通过数值检查，1
     * 表示非有限乘加，2
     * 表示要求非零的矩阵贡献全部消失。调用方检查启动及执行状态并回读逐实体状态后，才将相应结果交给散布或累加。空批不启动。
     *
     * @param[in] count 批次实体数。
     * @param[in] n 局部自由度数，范围 1 到 4。
     * @param[in] qCount 每实体积分点数。
     * @param[in] d 物理维数。
     * @param[in] op 所选热积分运算编号。
     * @param[in] weights 设备物理积分权重。
     * @param[in] values 设备基值，导热时不读取。
     * @param[in] gradients 设备物理梯度，仅导热读取。
     * @param[in] coefficient 与权重同布局的物理系数。
     * @param[in] ambient 仅对流使用的逐点环境温度。
     * @param[in] scales 二维厚度或三维单位尺度。
     * @param[out] matrices 需要矩阵时的设备输出，否则可为空。
     * @param[out] loads 需要载荷时的设备输出，否则可为空。
     * @param[out] errors 长度为 count 的设备状态数组。
     * @pre 调用方已检查物理系数、求积规则和数组容量，设备输入与写入区互不交叠。
     */
    void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op, const double* weights,
                       const double* values, const double* gradients, const double* coefficient, const double* ambient,
                       const double* scales, double* matrices, double* loads, int* errors);

    /*!
     * @brief 逐实体累加两份布局相同的局部载荷。
     *
     * @details 每个实体的第 k 个分量在 e*n+k，结果覆盖同一线性位置。核对每实体覆盖一个状态，任一求和结果非有限时为
     * 1，否则为 0。可串接逐源积分，保留每次加法的检查点。非空批以每块 128 线程提交到默认流，网格最多 65535
     * 块。空批直接返回。结果和状态的读取需要等待设备完成。
     *
     * @param[in] count 实体数。
     * @param[in] n 每实体局部载荷长度。
     * @param[in] a 左载荷，长度为 count*n。
     * @param[in] b 与 a 同序同形的右载荷。
     * @param[out] out 独立设备结果，长度为 count*n。
     * @param[out] errors 每实体一个设备状态字。
     * @pre 输入与输出布局一致且可由当前设备访问。
     */
    void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out, int* errors);

    /*!
     * @brief 在主机检查一段物性样本，返回首个失败点或样本总数。
     *
     * @details 按局部求积顺序检查取样状态和导热率。瞬态同时检查焓差求积状态、
     * 有效热容及焓差的可用性。检查规则与设备批量积分一致。
     *
     * @param[in] samples 按同一单元的求积顺序保存的主机样本。
     * @param[in] transient 是否检查有效热容和焓差。
     * @return 失败点的局部下标，无失败时返回 samples.size()。
     */
    [[nodiscard]] std::size_t firstInvalidMaterialPoint(std::span<const MaterialPointSample> samples, bool transient);

    /*!
     * @brief 从设备物性样本同步生成一批单元贡献。
     *
     * @details 直接读取取样模块产生的设备数组。几何表与材料样本必须按同一批单元
     * 及局部积分点顺序排列。稳态只写导热矩阵，瞬态同时生成一致容量矩阵和有向蓄热向量。
     *
     * @par 启动、生命周期与状态
     * 非空批在主机侧检查维数、形状、精度阶、索引范围及必需指针，然后在当前设备
     * 的默认流上提交一次网格步幅核函数。入口检查启动并同步该流。数组、材料样本和
     * 结果均驻留设备，空批直接返回。调用方负责实际存储容量和指针归属。
     *
     * 每个单元独立检查截面尺度、物性样本和积分结果。成功单元写回全部所需贡献。
     * 失败单元仅覆盖本次状态，调用方须在后续散布或残差计算前检查这些状态。
     * invalidSample 时可用失败点下标查询原输入记录，取得该点的物性字段和底层状态。
     *
     * @param[in] batch 预先验证的同类 P1 单元积分表与材料样本。
     * @param[out] out 独立的设备矩阵、向量与状态数组。
     * @pre 非空批对所有必需数组提供足够存储。借用的数据在当前设备有效且已对默认流可见，
     * 输出之间以及输入与输出之间均不重叠。
     * @throws std::invalid_argument 批次形状或必需指针非法。
     * @throws CudaError 设备启动或同步失败，输出可能不完整。
     *
     * @par 使用示例
     * batch 借用已准备的几何表和同序瞬态样本。下列设备数组由调用方分配。
     * @code{.cpp}
     * const emberfield::thermal::MaterialElementBatchOutput output{
     *     deviceConductivity, deviceCapacity, deviceStorage, deviceStatus.deviceData()
     * };
     * emberfield::operators::element::integrateMaterialElementsBatch(batch, output);
     * std::vector<emberfield::thermal::MaterialElementStatus> status(batch.count_);
     * deviceStatus.copyToHost(status);
     * for (std::size_t e = 0; e < status.size(); ++e) {
     *     if (status[e].code_ != emberfield::thermal::MaterialElementCode::ok) {
     *         reportElementFailure(e, status[e]);
     *         return;
     *     }
     * }
     * @endcode
     * deviceStatus 是由调用方持有的设备状态缓冲，reportElementFailure 由调用方实现。
     * 检查通过后，三个数值输出可以继续在设备上消费。稳态调用将容量和蓄热输出同时设为空指针。
     */
    void integrateMaterialElementsBatch(const MaterialElementBatchView& batch, const MaterialElementBatchOutput& out);

    /*!
     * @brief 归约单元状态，回读首个失败位置和总焓差误差估计。
     *
     * @details CUB 在默认流上从逐单元状态计算最小失败下标，并对成功单元的能量误差求和。
     * 调用方可复用归约结果缓冲及工作区。仅回读一个汇总记录，返回前数据传输已完成。
     * 调用方先判断失败位置，再判断整批误差是否可用于后续计算。
     *
     * @param[in] statuses 输入批次的设备状态数组。
     * @param[in,out] scratch 可复用设备暂存，容量不足时扩充。
     * @param[out] summary 一个元素的设备归约结果缓冲。
     * @return 主机批次汇总。空输入直接返回成功与零误差。
     * @pre 非空批的三个设备缓冲均采用当前设备的 Global 存储且彼此独立。
     * @throws std::invalid_argument 设备不匹配、批次超过 int 上限或结果缓冲长度不为 1。
     * @throws CudaError 工作区准备、归约或回读失败。
     */
    [[nodiscard]] MaterialElementSummary summarizeMaterialElements(const CudaBuffer<MaterialElementStatus>& statuses,
                                                                   CudaBuffer<std::byte>& scratch,
                                                                   CudaBuffer<MaterialElementSummary>& summary);

} // namespace emberfield::operators::element
