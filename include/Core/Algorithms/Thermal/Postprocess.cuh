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
        void sync();
        double finite(double value);
        void device(const Vector<double>& x);
    } // namespace postprocess_detail
    /*!
     * @brief 由节点温度重建一批 P1 单元的梯度与统计量。
     *
     * @details
     * 检查活动单元维数、物理体积、自由度索引和基函数梯度。设备算子按单元读取温度和仿射基函数梯度，形成温度梯度并计算该单元的最值、温度积分和储热量。
     *
     * 该入口负责临时上传单元数据，计算结束后把有效结果回读至主机。反复评估同一批单元时可借用设备版入口及预先准备的工作区。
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
     * @brief 按预先定位的自由度与权重插值温度。
     *
     * @details
     * 每个样本使用一到四个有效自由度。各权重有限且非负，权重总和在浮点容差内为一。设备从全局温度向量取对应分量并加权求和。
     *
     * 样本由调用者定位并按照所需的输出顺序提供。计算结束后只回读每个测点的一个标量，并检查有限性。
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
     * @details
     * 重置状态字，启动单元计算，再用设备检查验证温度派生量及按需校验热流。同步回读状态后才返回成功，结果仍保存在调用方的设备缓冲区。
     *
     * 适合反复借用已经上传的几何和输出空间。发现无效数值时抛出异常，调用方丢弃本次输出。
     *
     * @param[in] input 已验证的设备单元采样数组。
     * @param[in] count 要处理的单元数。
     * @param[in] temperature 设备节点温度数组。
     * @param[in] flux 是否同时验证热流派生量。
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
