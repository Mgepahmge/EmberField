/**
 * @file include/Core/Kernel/Sparse/System.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现热系统数值检查、组合和 Dirichlet 消元 kernel。
 *
 * @details 各个 kernel 对 CSR
 * 行、数值槽或向量逐项检查与更新。组合与消元保留针对原结构分配的数组，由上层验证维度和状态。
 */
/**
 * @namespace emberfield::kernels::system
 * @brief 计算离散热系统及约束消元所需的数据。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::kernels::system {

    /*!
     * @brief 写入互不重复的规定温度。
     *
     * @details 由每个约束槽读取全局自由度并写入规定温度，未出现在索引中的温度位置保持原值。
     *
     * 索引由上层验证，多个约束槽须对应不同自由度。
     *
     * @param[in] count 数量。
     *
     * @param[in] ids 编号。
     *
     * @param[in] g 值。
     * @param[in,out] x 目标。
     *
     * @pre 数组合法且无重复。
     *
     * @note 写副本，无返回。
     * @code
     * project<<<grid,128>>>(count, ids, g, x);
     * @endcode
     */
    __global__ void project(std::size_t count, const std::uint64_t* ids, const double* g, double* x) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            x[ids[i]] = g[i];
        }
    }

    /*!
     * @brief 检查温度场物理范围与规定值。
     *
     * @details 遍历设备温度分量检查有限性与非负性，同时按索引检查规定值是否实际满足。
     *
     * 状态由调用方清零，非零结果表明温度或约束检查失败。
     *
     * @param[in] n 维度。
     *
     * @param[in] x 场。
     *
     * @param[in] count 约束数。
     * @param[in] dofs 约束。
     *
     * @param[in] values 规定值。
     *
     * @param[in,out] flag 状态。
     *
     * @pre 数组有效。
     * @note 写状态，无返回。
     *
     * @code
     * temperature<<<grid,128>>>(n, x, count, dofs, values, flag);
     * @endcode
     */
    __global__ void temperature(std::size_t n, const double* x, std::size_t count, const std::uint64_t* dofs,
                                const double* values, int* flag) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            if (!isfinite(x[i]) || x[i] < 0) {
                atomicExch(flag, 1);
            }
            if (i < count && x[dofs[i]] != values[i]) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 检查行内严格列序、对角与有限数值。
     *
     * @details 按行检查列索引严格递增，存在本行对角项，且矩阵系数有限。
     *
     * 调用方提供可安全遍历的 CSR 偏移及足够的列索引和系数容量。状态由调用方清零。
     *
     * @param[in] n 行数。
     *
     * @param[in] rp 偏移。
     * @param[in] ci 列。
     *
     * @param[in] v 值。
     *
     * @param[in,out] flag 错误状态。
     *
     * @pre CSR基础结构有效。
     * @note 写状态，无返回。
     *
     * @code
     * canonical<<<grid,128>>>(n, rp, ci, v, flag);
     * @endcode
     */
    __global__ void canonical(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* v,
                              int* flag) {
        for (std::size_t r = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < n;
             r += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            bool diagonal = false;
            for (auto j = rp[r]; j < rp[r + 1]; ++j) {
                if ((j > rp[r] && ci[j] <= ci[j - 1]) || !isfinite(v[j])) {
                    atomicExch(flag, 1);
                }
                diagonal |= ci[j] == static_cast<std::int64_t>(r);
            }
            if (!diagonal) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 校验向量数值。
     *
     * @details 每个线程检查若干向量分量的有限性，任一失败使用原子标志通知调用方。
     *
     * 有效并且已清零的状态字由调用方提供。
     *
     * @param[in] n 数量。
     *
     * @param[in] x 向量。
     *
     * @param[in,out] flag 状态。
     * @pre 数组有效。
     *
     * @note 写状态，无返回。
     *
     * @code
     * finiteVector<<<grid,128>>>(n, x, flag);
     * @endcode
     */
    __global__ void finiteVector(std::size_t n, const double* x, int* flag) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            if (!isfinite(x[i])) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 比较同长结构数组。
     *
     * @details 逐项比较两个等长索引数组，常用于检查空间矩阵与热容量矩阵的行偏移和列索引是否一致。
     *
     * 在比较之前清零状态；可以连续比较两对缓冲区，并在最后统一读取错误标志。
     *
     * @param[in] n 长度。
     *
     * @param[in] a 左数组。
     *
     * @param[in] b 右数组。
     * @param[in,out] flag 状态。
     *
     * @pre 同设备。
     *
     * @note 写状态，无返回。
     *
     * @code
     * equalPattern<<<grid,128>>>(n, a, b, flag);
     * @endcode
     */
    __global__ void equalPattern(std::size_t n, const std::int64_t* a, const std::int64_t* b, int* flag) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            if (a[i] != b[i]) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 逐项组合空间与质量系数。
     *
     * @details 遍历共享 CSR 模式的数值槽位，将容量原位除以步长，并将缩放后的容量与空间系数相加写入系统矩阵。
     *
     * 输入和输出须提供完整槽位，调用方清零状态并在读取数值前确认未发生下溢或非有限结果。
     *
     * @param[in] n 非零数。
     *
     * @param[in] spatial S。
     * @param[in,out] mass 输入输出M/dt。
     *
     * @param[in] dt 步长。
     *
     * @param[out] out A。
     *
     * @param[in,out] flag 状态。
     * @pre 输入有限。
     *
     * @note 写候选，无返回。
     *
     * @code
     * combine<<<grid,128>>>(n, spatial, mass, dt, out, flag);
     * @endcode
     */
    __global__ void combine(std::size_t n, const double* spatial, double* mass, double dt, double* out, int* flag) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            const double old = mass[i], scaled = old / dt;
            out[i] = spatial[i] + scaled;
            mass[i] = scaled;
            if (!isfinite(scaled) || !isfinite(out[i]) || (old != 0 && scaled == 0)) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 相加历史项和外载荷。
     *
     * @details 将外载荷逐项加到已含历史项的右端，检查结果有限性。
     *
     * 调用方清零状态字并保留两个向量的设备存储，直到写入完成。
     *
     * @param[in] n 维度。
     *
     * @param[in] load 外载荷。
     *
     * @param[in,out] rhs 输入历史项及输出。
     * @param[in,out] flag 状态。
     *
     * @pre 同形。
     *
     * @note 写候选，无返回。
     *
     * @code
     * addLoad<<<grid,128>>>(n, load, rhs, flag);
     * @endcode
     */
    __global__ void addLoad(std::size_t n, const double* load, double* rhs, int* flag) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            rhs[i] += load[i];
            if (!isfinite(rhs[i])) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 用原矩阵同时执行规定值消元。
     *
     * @details 规定温度行替换为单位行，自由行的约束列贡献从右端扣除。输出矩阵指针为空时仅计算右端。
     *
     * 矩阵模式由调用者预先验证。约束掩码和温度按全局自由度排列；错误标志在调用前清零。
     *
     * @param[in] n 维度。
     *
     * @param[in] rp 偏移。
     *
     * @param[in] ci 列。
     * @param[in] old 原矩阵。
     *
     * @param[in] oldRhs 原右端。
     *
     * @param[in] mask 已知掩码。
     *
     * @param[in] g 已知值。
     * @param[out] out 新矩阵。
     *
     * @param[out] rhs 新右端。
     *
     * @param[in,out] flag 状态。
     *
     * @pre 规范图含全对角。
     * @note 写候选，无返回。
     *
     * @code
     * eliminate<<<grid,128>>>(n, rp, ci, old, oldRhs, mask, g, out, rhs, flag);
     * @endcode
     */
    __global__ void eliminate(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* old,
                              const double* oldRhs, const unsigned char* mask, const double* g, double* out,
                              double* rhs, int* flag) {
        for (std::size_t r = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < n;
             r += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            double b = oldRhs[r];
            for (auto j = rp[r]; j < rp[r + 1]; ++j) {
                const auto c = ci[j];
                if (mask[r]) {
                    if (out) {
                        out[j] = c == static_cast<std::int64_t>(r) ? 1 : 0;
                    }
                }
                else if (mask[c]) {
                    const double correction = old[j] * g[c];
                    b -= correction;
                    if (out) {
                        out[j] = 0;
                    }
                    if (!isfinite(correction) || !isfinite(b)) {
                        atomicExch(flag, 1);
                    }
                }
                else {
                    if (out) {
                        out[j] = old[j];
                    }
                }
            }
            rhs[r] = mask[r] ? g[r] : b;
            if (!isfinite(rhs[r])) {
                atomicExch(flag, 1);
            }
        }
    }
} // namespace emberfield::kernels::system
