/**
 * @file include/Core/Operators/Assembly/ThermalElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动热有限元积分及局部载荷加法 kernel。
 *
 * @details
 * 原语借用已经对齐的设备表、系数和输出数组，按批次大小分配启动网格。数值错误按实体写入状态，调用方在读取前负责同步。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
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

} // namespace emberfield::operators::element
