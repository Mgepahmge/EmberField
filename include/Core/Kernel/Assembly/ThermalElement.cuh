/**
 * @file include/Core/Kernel/Assembly/ThermalElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备批量热积分和局部载荷相加 kernel。
 *
 * @details elementKernel 对均质批次执行体积分或侧积分，每个实体的矩阵、载荷和数值状态分别写出。
 * 带权贡献通过 scaledProduct 计算，addKernel 用于合并局部自由度顺序一致的载荷。
 * 调用方提供设备积分表和结果存储，并在计算完成后解释逐实体状态。
 * materialElementKernel 直接读取变物性样本，复用相同的积分计算，并按单元提交全部贡献。
 */
/**
 * @namespace emberfield::kernels::element
 * @brief 计算热单元矩阵和载荷所需的批量积分。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/MaterialElement.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

namespace emberfield::kernels::element {
    using namespace thermal;

    inline constexpr auto noFailedCell = std::numeric_limits<std::size_t>::max();

    /**
     * @struct MaterialStatusAt
     * @brief 将一个单元状态映射为可由 CUB 归约的记录。
     */
    struct MaterialStatusAt {
        const MaterialElementStatus* statuses_; //!< 借用的设备状态数组。

        /*! @brief 失败时保留本单元下标，成功时贡献本单元的焓差误差估计。 */
        __host__ __device__ MaterialElementSummary operator()(int i) const {
            const auto status = statuses_[i];
            return status.code_ == MaterialElementCode::ok
                ? MaterialElementSummary{noFailedCell, {}, status.enthalpyError_}
                : MaterialElementSummary{static_cast<std::size_t>(i), status, 0};
        }
    };

    /**
     * @struct MergeMaterialStatus
     * @brief 保留最早失败位置，同时累计独立单元的误差估计。
     */
    struct MergeMaterialStatus {
        /*! @brief 返回合并的诊断及误差估计。 */
        __host__ __device__ MaterialElementSummary operator()(MaterialElementSummary a,
                                                              MaterialElementSummary b) const {
            auto result = a.failedCell_ <= b.failedCell_ ? a : b;
            result.enthalpyError_ = a.enthalpyError_ + b.enthalpyError_;
            return result;
        }
    };

    /*!
     * @brief 通过尾数与指数分离计算最多五个因子的乘积。
     *
     * @details 对每个非零因子使用 frexp 分解为带符号尾数乘以二的整数次幂。
     * 逐项相乘尾数并累加指数，最后调用 scalbn 一次恢复尺度。任一因子为零时立即返回零。
     * 这种顺序避免在一大一小的因子相遇前先形成过大或过小的中间乘积。
     * 最终恢复尺度仍受 double 可表示范围限制，由调用者检查非有限结果或识别整体下溢。
     *
     * @param[in] a 第一个有限因子。
     * @param[in] b 第二个有限因子。
     * @param[in] c 第三个有限因子。
     * @param[in] d 第四个有限因子，缺省为 1。
     * @param[in] e 第五个有限因子，缺省为 1。
     * @return 恢复尺度后的 double 乘积。
     *
     * @code{.cpp}
     * const double contribution = scaledProduct(sectionScale, weight, conductivity, gradientA, gradientB);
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
     * @brief 记录局部热积分中出现的非有限值。
     *
     * @param[in] x 待检查的贡献或累计值。
     * @param[in,out] error 当前线程持有的实体状态。x 非有限时置为 1，有限时保留原值。
     */
    __device__ void finite(double x, int& error) {
        if (!isfinite(x)) {
            error = 1;
        }
    }

    /*!
     * @brief 将一个单元的积分累加到线程私有矩阵和载荷。
     *
     * @details 普通路径借用标量系数数组。物性路径在设备上直接从已有样本读取导热率、
     * 有效体积热容或有向焓差，三个量共用相同的积分和数值检查。
     * 调用前须将所需的局部累加数组置零。矩阵只累加上三角，由外层决定写回时机。
     *
     * @param[in] e 批内单元或侧下标。
     * @param[in] n 局部自由度数，范围为 1 到 4。
     * @param[in] qCount 每实体的积分点数。
     * @param[in] d 物理维数。
     * @param[in] op 热积分编号，物性样本路径仅使用导热、容量和有符号体积分。
     * @param[in] weights 物理积分权重。
     * @param[in] values 对应各点的基函数值，导热分支不读取。
     * @param[in] gradients 对应各点的物理梯度，仅导热分支读取。
     * @param[in] coefficient 逐点标量系数，materialSamples 有效时可为空。
     * @param[in] ambient 逐点环境温度，仅对流分支读取。
     * @param[in] scales 逐实体截面尺度。
     * @param[in] materialSamples 逐点物性样本，普通标量路径传空。
     * @param[in,out] matrix 已清零的局部矩阵，运算不产生矩阵时可为空。
     * @param[in,out] load 已清零的局部向量，运算不产生向量时可为空。
     * @retval 0 局部贡献通过检查。
     * @retval 1 出现非有限乘加。
     * @retval 2 要求非零的矩阵贡献全部消失。
     */
    __device__ int accumulateElement(std::size_t e, unsigned n, unsigned qCount, unsigned d, int op,
                                     const double* weights, const double* values, const double* gradients,
                                     const double* coefficient, const double* ambient, const double* scales,
                                     const MaterialPointSample* materialSamples, double* matrix, double* load) {
        int error = 0;
        bool positive = false, nonzero = false;
        for (unsigned q = 0; q < qCount; ++q) {
            const auto point = e * qCount + q;
            const auto base = point * n;
            const double w = weights[point], s = scales[e];
            const double c = materialSamples ? (op == 0       ? materialSamples[point].conductivity_
                                                    : op == 1 ? materialSamples[point].enthalpy_.meanCapacity
                                                              : materialSamples[point].enthalpy_.difference)
                                             : coefficient[point];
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
        return error;
    }

    /*!
     * @brief 分批计算热单元矩阵及局部载荷，并逐实体报告数值状态。
     *
     * @details 每个线程按网格步长处理若干实体。处理某个实体时，在线程私有数组内完成该实体的逐点积分。
     * 局部矩阵容量为 16 项，局部载荷容量为 4 项，因此适用于局部自由度数最多为 4 的批次。
     * 体单元与边界侧由上层按相同维数、局部自由度数和积分点数分批。
     *
     * @par 扁平数组布局
     * 对批内实体 e、求积点 q，令 p=e*qCount+q。
     * 权重、物理系数与对流环境温度使用 p 作为索引，截面尺度使用 e。
     * 基值 N_a 位于 values[p*n+a]，物理梯度的第 k 个分量位于 gradients[(p*n+a)*d+k]。
     * 矩阵按实体保存，每个实体 n*n 项行主序数值。载荷按实体保存，每个实体 n 项。
     *
     * @par 逐点积分
     * 以 s、w、c 分别表示实体尺度、物理积分权重和当前系数，按 op 计算：
     * - 导热（0）累加 s*w*c 乘两基函数物理梯度的内积。实现逐分量计算带权乘积，再把各分量相加。
     * - 容量（1）累加 s*w*c*N_a*N_b，保留不同温度自由度之间的耦合。
     * - 体源（2）向载荷累加 s*w*c*N_a，正源表示输入热量。
     * - 外向通量（3）向载荷累加 -s*w*c*N_a，正通量表示能量离开计算域。
     * - 对流（4）累加矩阵 s*w*c*N_a*N_b，同时累加环境载荷 s*w*c*T∞*N_a。
     *
     * 矩阵仅计算 b>=a 的项，写回时镜像到下三角。所有局部累计量从零开始。
     * 带权乘积使用 scaledProduct，逐项检查贡献及累加结果的有限性。
     *
     * @par 写回、状态与成本
     * 每个非空输出指针都会收到本实体对应的完整矩阵或载荷，即使该实体的状态非零。
     * errors[e] 为 0 时表示通过检查，为 1 时表示非有限乘加，为 2 时表示需要非零的矩阵贡献全部变为零。
     * 状态 2 只在此前没有非有限错误，且运算为导热、容量或存在正换热系数的对流时设置。
     * 例如全零换热系数的对流可得到合法零矩阵和零载荷。
     * 调用方在返回本批结果前检查每个实体状态。
     * 每个实体的导热工作量为 O(qCount*n²*d)，容量与对流为 O(qCount*n²)，体源与通量为 O(qCount*n)。
     *
     * @param[in] count 体单元或边界侧的数量。
     * @param[in] n 每个实体的局部自由度数，范围为 1 到 4。
     * @param[in] qCount 每个实体的积分点数。
     * @param[in] d 物理维数，通常为 2 或 3。
     * @param[in] op 导热 0、容量 1、体源 2、外向通量 3、对流 4。
     * @param[in] weights 长度为 count*qCount 的物理积分权重。
     * @param[in] values 长度为 count*qCount*n 的基值表，导热分支不读取。
     * @param[in] gradients 长度为 count*qCount*n*d 的物理梯度表，仅导热分支读取。
     * @param[in] coefficient 各点的导热率、体积热容、源密度、通量或换热系数。
     * @param[in] ambient 各点环境绝对温度，只有对流分支读取。
     * @param[in] scales 长度为 count 的物理尺度，二维为厚度，三维为 1。
     * @param[out] matrices 所需的矩阵输出，长度为 count*n*n。仅需载荷时可传空指针。
     * @param[out] loads 所需的载荷输出，长度为 count*n。仅需矩阵时可传空指针。
     * @param[out] errors 长度为 count 的设备状态数组，每项由对应线程覆盖。
     * @pre 调用方已验证积分规则、物理参数和缓冲区尺寸。写入目标相互独立且不与输入交叠。
     * @note 上层负责提交设备操作、等待完成并检查状态，成功后才消费结果。
     *
     * @see emberfield::kernels::element::scaledProduct
     */
    __global__ void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op,
                                  const double* weights, const double* values, const double* gradients,
                                  const double* coefficient, const double* ambient, const double* scales,
                                  double* matrices, double* loads, int* errors) {
        for (std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
             e += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            double matrix[16] = {}, load[4] = {};
            const int error = accumulateElement(e, n, qCount, d, op, weights, values, gradients, coefficient, ambient,
                                                scales, nullptr, matrix, load);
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
     * @brief 定位首个不可用于单元积分的物性样本。
     *
     * @details 稳态只检查取样状态及正有限导热率。瞬态还要求焓差求积成功、
     * 有效热容为正有限值，且焓差有限。降温产生的负焓差及同温的零焓差均有效。
     * 返回 count 时全段有效。
     *
     * @param[in] samples 当前执行端可读的同一单元的逐点样本。
     * @param[in] count 样本数。
     * @param[in] transient 是否要求有效热容和焓差。
     * @return 第一个非法样本的局部下标，全部通过时返回 count。
     */
    __host__ __device__ inline std::size_t firstInvalidMaterialPoint(const MaterialPointSample* samples,
                                                                     std::size_t count, bool transient) {
        for (std::size_t q = 0; q < count; ++q) {
            const auto& sample = samples[q];
            const auto& enthalpy = sample.enthalpy_;
            if (sample.failedField_ != MaterialSampleField::none ||
                !(sample.conductivity_ > 0 && sample.conductivity_ <= DBL_MAX) ||
                (transient &&
                 (enthalpy.status != EnthalpyStatus::ok ||
                  !(enthalpy.meanCapacity > 0 && enthalpy.meanCapacity <= DBL_MAX) ||
                  !(enthalpy.difference >= -DBL_MAX && enthalpy.difference <= DBL_MAX) ||
                  !(enthalpy.estimatedError >= 0 && enthalpy.estimatedError <= DBL_MAX)))) {
                return q;
            }
        }
        return count;
    }

    /*!
     * @brief 从驻留设备的积分点物性样本生成单元矩阵和焓差向量。
     *
     * @details 每线程处理独立单元。检查厚度及全部样本后，使用通用积分原语计算
     * 导热矩阵，瞬态再计算容量矩阵和有向焓差向量。全部计算通过后统一写回本单元，
     * 并按行主序镜像矩阵上三角。失败时只写状态，保留已有的数值输出。
     *
     * @par 工作区与成本
     * 单元内的导热矩阵、容量矩阵和蓄热向量在私有数组中分别累计。
     * 一个线程依次处理其网格步幅下标，无需与其他线程共享中间量。
     * 对 n 个局部自由度、Q 个积分点和 d 维梯度，导热耗时量级为 O(Q*n²*d)，
     * 瞬态另包含 O(Q*n²) 的容量积分和 O(Q*n) 的焓差积分。
     *
     * @param[in] batch 已校验的设备批次。
     * @param[out] out 独立的设备输出数组。
     */
    __global__ void materialElementKernel(MaterialElementBatchView batch, MaterialElementBatchOutput out) {
        const auto n = batch.dofs_;
        const auto qCount = batch.points_;
        const auto d = batch.dimension_;
        const bool transient = out.capacity_ != nullptr;
        for (std::size_t e = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < batch.count_;
             e += std::size_t(gridDim.x) * blockDim.x) {
            const auto scale = batch.scales_[e];
            if (!(scale > 0 && scale <= DBL_MAX) || (d == 3 && scale != 1)) {
                out.status_[e] = {MaterialElementCode::invalidScale, 0};
                continue;
            }
            const auto invalid = firstInvalidMaterialPoint(batch.samples_ + e * qCount, qCount, transient);
            if (invalid != qCount) {
                out.status_[e] = {MaterialElementCode::invalidSample, static_cast<unsigned>(invalid)};
                continue;
            }
            double conductivity[16]{}, capacity[16]{}, storage[4]{};
            double enthalpyError = 0;
            int error = accumulateElement(e, n, qCount, d, 0, batch.weights_, batch.values_, batch.gradients_, nullptr,
                                          nullptr, batch.scales_, batch.samples_, conductivity, nullptr);
            if (!error && transient) {
                error = accumulateElement(e, n, qCount, d, 1, batch.weights_, batch.values_, batch.gradients_, nullptr,
                                          nullptr, batch.scales_, batch.samples_, capacity, nullptr);
                if (!error) {
                    error = accumulateElement(e, n, qCount, d, 2, batch.weights_, batch.values_, batch.gradients_,
                                              nullptr, nullptr, batch.scales_, batch.samples_, nullptr, storage);
                    for (unsigned q = 0; q < qCount; ++q) {
                        const auto p = e * qCount + q;
                        enthalpyError +=
                            scaledProduct(scale, ::fabs(batch.weights_[p]), batch.samples_[p].enthalpy_.estimatedError);
                    }
                    finite(enthalpyError, error);
                }
            }
            if (error) {
                out.status_[e] = {
                    error == 2 ? MaterialElementCode::numericalUnderflow : MaterialElementCode::numericalOverflow, 0};
                continue;
            }
            for (unsigned a = 0; a < n; ++a) {
                if (transient) {
                    out.storage_[e * n + a] = storage[a];
                }
                for (unsigned b = 0; b < n; ++b) {
                    const auto upper = a <= b ? a * n + b : b * n + a;
                    const auto target = (e * n + a) * n + b;
                    out.conductivity_[target] = conductivity[upper];
                    if (transient) {
                        out.capacity_[target] = capacity[upper];
                    }
                }
            }
            out.status_[e] = {MaterialElementCode::ok, 0, enthalpyError};
        }
    }

    /*!
     * @brief 对同一实体批中的两组载荷逐局部自由度相加。
     *
     * @details 线程以网格步长遍历实体。对每个实体从第一个局部自由度开始，
     * 读取 a[e*n+k] 和 b[e*n+k]，将加和写入同一位置的 out。
     * 本实体状态从零开始，任一分量加和非有限时置为 1，处理完所有分量后写入 errors[e]。
     * 静态及动态体源流程可用该操作保持逐源积算及数值检查的顺序。
     * 工作量随 count*n 线性增长，每个线程只需要一个局部状态字。
     *
     * @param[in] count 批次实体数。
     * @param[in] n 每个实体的局部载荷长度。
     * @param[in] a 长度为 count*n 的左载荷。
     * @param[in] b 长度为 count*n 的右载荷，实体和局部编号与 a 一致。
     * @param[out] out 长度为 count*n 的设备结果，所有分量均会写入。
     * @param[out] errors 长度为 count 的设备状态。零表示本实体全体加和有限。
     * @pre 缓冲区可由当前设备访问，输入与输出无交叠。
     * @note 上层检查本批状态后可将输出作为后续体源累加或散布的输入。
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
