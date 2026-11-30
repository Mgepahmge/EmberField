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
     * @brief 按实体并行计算完整局部贡献，一个批次一个kernel，不逐单元调度。
     *
     * @details
     * 按实体遍历物理积分点，根据算子类型生成导热、容量、体源、向外通量或对流贡献。矩阵按实体及局部行主序写出，向量按实体和局部自由度写出。
     *
     * 系数及物理权重按实体和积分点展平。只传入所选运算需要的输出，逐实体状态供调用方在同步后检查。
     * 调用方负责在消费设备结果之前完成同步。
     *
     * @param[in] count 实体数。
     * @param[in] n 局部DOF。
     * @param[in] qCount 点数。
     * @param[in] d 维数。
     * @param[in] op 运算种类。
     * @param[in] weights 权重。
     * @param[in] values 基值。
     * @param[in] gradients 实际梯度。
     * @param[in] coefficient 系数。
     * @param[in] ambient 环境温度。
     * @param[in] scales 厚度。
     * @param[out] matrices 矩阵输出。
     * @param[out] loads 向量输出。
     * @param[out] errors 每实体状态。
     * @pre 已校验输入。
     * @note 写完整输出，不返回值。
     * @code
     * elementKernel(count, n, qCount, d, op, weights, values, gradients, coefficient, ambient, scales, matrices, loads,
     * errors);
     * @endcode
     */
    void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op, const double* weights,
                       const double* values, const double* gradients, const double* coefficient, const double* ambient,
                       const double* scales, double* matrices, double* loads, int* errors);

    /*!
     * @brief 同源向量逐实体相加并回报范围错误。
     *
     * @details 按实体对两个局部载荷的对应分量求和，结果与源采用相同的实体及局部自由度布局。
     *
     * 每个实体具有一个状态项，调用方检查后再将本批结果送入组装。 调用方负责在消费设备结果之前完成同步。
     *
     * @param[in] count 实体数。
     *
     * @param[in] n 局部维数。
     *
     * @param[in] a 左输入。
     *
     * @param[in] b 右输入。
     * @param[out] out 输出。
     *
     * @param[out] errors 状态。
     *
     * @pre 形状及设备同源。
     * @note 写完整结果，无返回值。
     *
     * @code
     * addKernel(count, n, a, b, out, errors);
     * @endcode
     */
    void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out, int* errors);

} // namespace emberfield::operators::element
