/** @file ThermalElement.cuh @brief 借用数组和临时空间的计算接口。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::operators::element {
    using namespace thermal;
    /** @brief 按实体并行计算完整局部贡献，一个批次一个kernel，不逐单元调度。
     * @param count 实体数。@param n 局部DOF。@param qCount 点数。@param d 维数。
     * @param op 运算种类。@param weights 权重。@param values 基值。@param gradients 实际梯度。
     * @param coefficient 系数。@param ambient 环境温度。@param scales 厚度。
     * @param matrices 矩阵输出。@param loads 向量输出。@param errors 每实体状态。
     * @pre 已校验输入。@note 写完整输出，不返回值。
     * @code elementKernel(...); @endcode */
    void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op, const double* weights,
                       const double* values, const double* gradients, const double* coefficient, const double* ambient,
                       const double* scales, double* matrices, double* loads, int* errors);

    /** @brief 同源向量逐实体相加并回报范围错误。
     * @param count 实体数。@param n 局部维数。@param a 左输入。@param b 右输入。
     * @param out 输出。@param errors 状态。@pre 形状及设备同源。
     * @note 写完整结果，无返回值。@code addKernel(...); @endcode */
    void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out, int* errors);

} // namespace emberfield::operators::element
