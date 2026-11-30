/**
 * @file include/Core/Kernel/Assembly/ThermalElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备批量热积分和局部载荷相加 kernel。
 *
 * @details 线程按实体读取积分权重、基值和系数，分别写入局部矩阵或载荷并留下数值状态。批次配置和临时资源由上层负责。
 */
/**
 * @namespace emberfield::kernels::element
 * @brief 计算热单元矩阵和载荷所需的批量积分。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::kernels::element {
    using namespace thermal;
    /*!
     * @brief 以指数分解计算五因子乘积，避免非必要中间溢出。
     * @param[in] a 因子。
     * @param[in] b 因子。
     * @param[in] c 因子。
     * @param[in] d 因子。
     * @param[in] e 因子。
     * @pre 输入有限。
     * @return 最终double乘积，可由调用者检测范围。
     * @code
     * auto v=scaledProduct(s,w,k,ga,gb);
     * @endcode
     */
    __device__ double scaledProduct(double a, double b, double c, double d = 1, double e = 1) {
        const double factors[5] = {a, b, c, d, e};
        double mantissa = 1;
        int exponent = 0;
        for (int i = 0; i < 5; ++i) {
            if (factors[i] == 0) {
                return 0;
            }
            int shift = 0;
            mantissa *= frexp(factors[i], &shift);
            exponent += shift;
        }
        return scalbn(mantissa, exponent);
    }

    /*!
     * @brief 检查设备浮点有限性。
     *
     * @param[in] x 量。
     *
     * @param[in] error 本实体状态。
     * @pre error初始化0。
     *
     * @note 无返回值，失败记录1。
     *
     * @code
     * finite(x,error);
     * @endcode
     */
    __device__ void finite(double x, int& error) {
        if (!isfinite(x)) {
            error = 1;
        }
    }

    /*!
     * @brief 按实体并行计算完整局部贡献，一个批次一个kernel，不逐单元调度。
     *
     * @details
     * 按实体遍历物理积分点，根据算子类型生成导热、容量、体源、向外通量或对流贡献。矩阵按实体及局部行主序写出，向量按实体和局部自由度写出。
     *
     * 系数及物理权重按实体和积分点展平。只传入所选运算需要的输出，逐实体状态供调用方在同步后检查。
     *
     * @param[in] count 实体数。
     *
     * @param[in] n 局部DOF。
     *
     * @param[in] qCount 点数。
     *
     * @param[in] d 维数。
     * @param[in] op 运算种类。
     *
     * @param[in] weights 权重。
     *
     * @param[in] values 基值。
     *
     * @param[in] gradients 实际梯度。
     * @param[in] coefficient 系数。
     *
     * @param[in] ambient 环境温度。
     *
     * @param[in] scales 厚度。
     * @param[out] matrices 矩阵输出。
     *
     * @param[out] loads 向量输出。
     *
     * @param[out] errors 每实体状态。
     * @pre 已校验输入。
     *
     * @note 写完整输出，不返回值。
     * @code
     * elementKernel<<<grid,128>>>(count, n, qCount, d, op, weights, values, gradients, coefficient, ambient, scales,
     * matrices, loads, errors);
     * @endcode
     */
    __global__ void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op,
                                  const double* weights, const double* values, const double* gradients,
                                  const double* coefficient, const double* ambient, const double* scales,
                                  double* matrices, double* loads, int* errors) {
        for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
             e += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            double matrix[16] = {}, load[4] = {};
            int error = 0;
            bool positive = false, nonzero = false;
            for (unsigned q = 0; q < qCount; ++q) {
                const auto point = e * qCount + q;
                const auto base = point * n;
                const double w = weights[point], c = coefficient[point], s = scales[e];
                if (op == 4) {
                    positive |= c > 0;
                }
                for (unsigned a = 0; a < n; ++a) {
                    if (op == 2 || op == 3 || op == 4) {
                        const double term = scaledProduct(s, w, c, values[base + a],
                                                          op == 4       ? ambient[point]
                                                              : op == 3 ? -1
                                                                        : 1);
                        finite(term, error);
                        load[a] += term;
                        finite(load[a], error);
                    }
                    if (op == 0 || op == 1 || op == 4) {
                        for (unsigned b = a; b < n; ++b) {
                            double term = 0;
                            if (op == 0) {
                                for (unsigned k = 0; k < d; ++k) {
                                    const double component = scaledProduct(s, w, c, gradients[(base + a) * d + k],
                                                                           gradients[(base + b) * d + k]);
                                    finite(component, error);
                                    term += component;
                                    finite(term, error);
                                }
                            }
                            else {
                                term = scaledProduct(s, w, c, values[base + a], values[base + b]);
                            }
                            finite(term, error);
                            matrix[a * n + b] += term;
                            finite(matrix[a * n + b], error);
                            nonzero |= term != 0;
                        }
                    }
                }
            }
            if (!error && (op == 0 || op == 1 || (op == 4 && positive)) && !nonzero) {
                error = 2;
            }
            for (unsigned a = 0; a < n; ++a) {
                if (loads) {
                    loads[e * n + a] = load[a];
                }
                if (matrices) {
                    for (unsigned b = a; b < n; ++b) {
                        matrices[e * n * n + a * n + b] = matrix[a * n + b];
                        matrices[e * n * n + b * n + a] = matrix[a * n + b];
                    }
                }
            }
            errors[e] = error;
        }
    }

    /*!
     * @brief 同源向量逐实体相加并回报范围错误。
     *
     * @details 按实体对两个局部载荷的对应分量求和，结果与源采用相同的实体及局部自由度布局。
     *
     * 每个实体具有一个状态项，调用方检查后再将本批结果送入组装。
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
     * addKernel<<<grid,128>>>(count, n, a, b, out, errors);
     * @endcode
     */
    __global__ void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out,
                              int* errors) {
        for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
             e += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            int error = 0;
            for (unsigned k = 0; k < n; ++k) {
                const auto i = e * n + k;
                out[i] = a[i] + b[i];
                finite(out[i], error);
            }
            errors[e] = error;
        }
    }
} // namespace emberfield::kernels::element
