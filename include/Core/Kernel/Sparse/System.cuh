/**
 * @file include/Core/Kernel/Sparse/System.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现热系统数值检查、组合和 Dirichlet 消元 kernel。
 *
 * @details 提供热系统设备检查、后向 Euler 数值组合及规定温度消元。各算子借用已有 CSR
 * 和向量存储，组合与消元沿用原稀疏槽布局。调用方负责结构验证、缓冲区管理和错误标志回读。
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
     * @brief 在设备温度向量上原位施加离散规定温度。
     *
     * @details 线程以网格步长遍历约束列表，将 g[i] 写入
     * x[ids[i]]。约束列表的顺序与温度向量的全局顺序无关。未列出的温度分量保持原值。
     *
     * @param[in] count 约束条目数。
     * @param[in] ids 互异且有效的全局温度自由度。
     * @param[in] g 与 ids 同序的规定值，单位 K。
     * @param[in,out] x 被投影的设备温度向量。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void project(std::size_t count, const std::uint64_t* ids, const double* g, double* x) {
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
            x[ids[i]] = g[i];
        }
    }

    /*!
     * @brief 并行检查全场绝对温度及稀疏规定值的一致性。
     *
     * @details 网格步长循环遍历全部 n 个温度分量，任何非有限值或负数都使设备标志置 1。索引 i 小于 count 时，额外对第 i
     * 条约束执行 x[dofs[i]] 与 values[i]
     * 的精确比较。于是同一次启动同时检查全场物理范围和规定位置的历史温度，无需生成完整掩码。count
     * 为零时只执行全场检查。
     *
     * @param[in] n 温度向量长度。
     * @param[in] x 设备绝对温度，单位 K。
     * @param[in] count 稀疏约束数，范围 0 到 n。
     * @param[in] dofs 长度为 count 的有效温度索引。
     * @param[in] values 同序的有限非负规定温度。
     * @param[in,out] flag 已清零的设备状态字。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 检查热系统 CSR 的列顺序、显式对角及系数有限性。
     *
     * @details 每线程按网格步长处理全局行。在合法 CSR
     * 行区间内扫描列号与数值，对相邻列要求严格递增，防止排序错误和重复列。每行包括等于行号的列槽，供施加规定温度时写入单位对角。显式零对角在此检查中合法。偏移单调和列号有效性由存储层预先验证，kernel
     * 以这些结构直接读取数组。
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rp 已验证的 n+1 项 CSR 行偏移。
     * @param[in] ci 已验证范围的原 CSR 列号。
     * @param[in] v 原 CSR 系数。
     * @param[in,out] flag 检查前清零，任一行失败时置 1。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 检查设备热系统向量的每个分量是否有限。
     *
     * @details 线程按网格步长遍历全向量，发现 NaN 或无穷时原子置位。全部线程继续扫描，共用状态字，向量内容保持可读。
     *
     * @param[in] n 分量数。
     * @param[in] x 设备向量。
     * @param[in,out] flag 检查前清零，失败时置 1。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 逐项比较同长度的 64 位 CSR 结构数组。
     *
     * @details 行偏移和列号可以分两次启动并共享同一状态字，只要任一位置不同就会置
     * 1。上层在调用前核对长度，并在两次比较完成后读取状态。
     *
     * @param[in] n 待比较条目数。
     * @param[in] a 第一份设备结构数组。
     * @param[in] b 第二份设备结构数组。
     * @param[in,out] flag 比较前由调用方初始化，可跨同一次检查的两次启动累计。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 逐槽构造后向 Euler 左端与供历史项乘法使用的缩放容量。
     *
     * @details 在一次设备遍历中生成左端数值和历史项所需的容量系数。
     *
     * @par 数值写回
     * 各线程按网格步长访问存储槽。先保存旧容量 M_j，再计算 scaled=M_j/dt，将 spatial[j]+scaled 写入 out[j]，并把 scaled
     * 写回 mass[j]。两个目标的结构均由外部按照相同 CSR 模式准备。调用结束后可用 mass 计算旧温度的历史项，用 out
     * 建立本步左端。
     *
     * @par 状态与复用
     * 缩放或相加非有限时置位。原容量非零而缩放结果为零也报告失败。所有写回已经发生，错误状态出现后应丢弃这些候选值。更换
     * dt 后须由上层从原始容量重算，避免对已经缩放的值再次除以 dt。工作量 O(n)，只访问数值数组。
     *
     * @param[in] n CSR 数值槽数。
     * @param[in] spatial 已准备的未消元空间系数。
     * @param[in,out] mass 进入时保存原始容量，退出时保存容量除以步长。
     * @param[in] dt 有限严格为正的实际时间步长。
     * @param[out] out 接收同结构的空间和缩放容量系数之和。
     * @param[in,out] flag 清零的设备状态字。
     * @pre 三个矩阵具有逐槽相同的稀疏结构，且数值存储互相独立。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 把当前外载原位叠加到后向 Euler 历史右端。
     *
     * @details 线程以网格步长遍历自由度，执行
     * rhs[i]+=load[i]，随后检查写入结果有限。该步骤之后，原始完整右端可供约束消元。
     *
     * @param[in] n 自由度数。
     * @param[in] load 当前时间步的全局外载。
     * @param[in,out] rhs 输入为历史项，输出为未消元完整右端。
     * @param[in,out] flag 预先清零的设备状态，非有限时置 1。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 按原 CSR 槽逐行执行规定温度消元，并写出右端。
     *
     * @details 根据掩码将已知温度贡献移到自由行右端，并在指定时同步改写矩阵数值。
     *
     * @par 约束行与自由行
     * 用 mask 的非零字节标记受约束的自由度。线程按网格步长处理矩阵行，并在原来行区间内顺序遍历系数。
     * 1. 受约束行的矩阵目标对角写 1，其余槽写 0，右端最终写 g[r]。
     * 2. 自由行遇到受约束列 c 时计算 A_rc*g[c] 并从当前 b 扣除，该矩阵槽同时置零。
     * 3. 自由行遇到自由列时保留原系数。右端写入逐项校正后的 b。
     *
     * @par 可选矩阵写出及状态
     * out
     * 为空时仍完成全部右端处理，可用于复用同一约束布局下已消元的左端。自由行扣除规定值始终使用原始矩阵系数。例如某自由行原右端为
     * 10、约束列系数为 -2 且规定值为 3，则校正后为 16。对称原阵中的两侧耦合均归零，现有 CSR 结构保留以供复用。
     * 非有限校正、累计值或最终右端均置位，已写槽可能包含失效数据。上层在检查成功后才消费输出。工作量 O(n+nnz)。
     *
     * @par 调用示例
     * 矩阵目标已按原 CSR 预分配时，可以与右端同时写出。
     * 后续步若保持同一个左端和掩码，可以用空矩阵目标只生成新右端。
     *
     * @code{.cpp}
     * // 状态初始化与本次消元在同一默认流中按序执行。
     * if (cudaMemset(flag, 0, sizeof(int)) != cudaSuccess) {
     *     return false;
     * }
     * eliminate<<<blocks, 128>>>(n, rp, ci, original, load, mask, prescribed, nullptr, rhs, flag);
     * if (cudaGetLastError() != cudaSuccess) {
     *     return false;
     * }
     * int status = 0;
     * return cudaMemcpy(&status, flag, sizeof(status), cudaMemcpyDeviceToHost) == cudaSuccess && status == 0;
     * @endcode
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rp 原 CSR 偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] old 未消元矩阵数值。
     * @param[in] oldRhs 未消元的全局右端。
     * @param[in] mask 长度为 n 的约束掩码。
     * @param[in] g 按全局行定位的设备规定值。
     * @param[out] out 可空的消元矩阵数值输出，保留原 CSR 槽布局。
     * @param[out] rhs 长度为 n 的消元右端。
     * @param[in,out] flag 预先清零的设备数值状态。
     * @pre 原输入为带全对角的规范 CSR，相关索引有效，写入区与输入独立。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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

    /*!
     * @brief 按已匹配的 CSR 槽组合导热和对流数值。
     *
     * @details 每个网格步幅下标覆盖一个数值槽。各线程独立相加并写出，
     * 仅通过状态字汇报非有限值。行偏移及列索引由调用方预先核对。
     *
     * @param[in] n 数值槽数。
     * @param[in] conductivity 同序导热系数。
     * @param[in] convection 同序对流系数。
     * @param[out] spatial 逐槽之和。
     * @param[in,out] flag 数值失败时原子置位的设备状态字。
     */
    __global__ void combineSpatial(std::size_t n, const double* conductivity, const double* convection, double* spatial,
                                   int* flag) {
        for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += std::size_t(gridDim.x) * blockDim.x) {
            const double value = conductivity[i] + convection[i];
            spatial[i] = value;
            if (!isfinite(value)) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 从空间矩阵乘积构造全节点功率残差及其自由节点投影。
     *
     * @details full 原先保存空间矩阵乘积。检查候选温度满足约束后，
     * 原地减去外载并在瞬态加上焓差除以步长。独立输出将约束行置零，
     * 以便求范数时仍能保留全残差中的反力。
     *
     * @param[in] n 全局自由度数。
     * @param[in] temperature 候选温度，单位 K。
     * @param[in] load 固定外载，单位 W。
     * @param[in] storage 节点焓差，单位 J，稳态为空。
     * @param[in] timeStep 瞬态实际步长，须正有限。
     * @param[in] constrained 全长约束掩码。
     * @param[in] prescribed 全长规定温度表。
     * @param[in,out] full 输入空间矩阵乘积并接收全长真实残差。
     * @param[out] free 接收约束行置零后的残差。
     * @param[in,out] flag 预清零的状态字，温度非法或残差非有限时原子置位。
     */
    __global__ void candidateResidual(std::size_t n, const double* temperature, const double* load,
                                      const double* storage, double timeStep, const unsigned char* constrained,
                                      const double* prescribed, double* full, double* free, int* flag) {
        for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += std::size_t(gridDim.x) * blockDim.x) {
            const auto value = temperature[i];
            if (!isfinite(value) || value < 0 || (constrained[i] && value != prescribed[i])) {
                atomicExch(flag, 1);
            }
            const double power = storage ? storage[i] / timeStep : 0;
            const double residual = (full[i] - load[i]) + power;
            full[i] = residual;
            free[i] = constrained[i] ? 0 : residual;
            if (!isfinite(residual)) {
                atomicExch(flag, 1);
            }
        }
    }

    /*!
     * @brief 在自由行松弛更新并记录是否存在可表示的变化。
     *
     * @details 线程按网格步长遍历全局节点。规定行沿用已经精确投影的温度。
     * 自由行只由一个线程写入，发生可表示变化时原子置位共享状态。
     * 一般松弛系数用融合乘加更新，系数为 1 时直接保留线性候选的精度。
     *
     * @param[in] n 全局节点数。
     * @param[in] linear 已复核的线性候选温度。
     * @param[in] constrained 全长约束掩码。
     * @param[in] omega 固定松弛系数，范围 (0,1]。
     * @param[in,out] current 当前候选温度，只更新自由行。
     * @param[in,out] changed 已清零的设备标志，值发生变化时原子置位。
     */
    __global__ void relaxTemperature(std::size_t n, const double* linear, const unsigned char* constrained,
                                     double omega, double* current, int* changed) {
        for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += std::size_t(gridDim.x) * blockDim.x) {
            if (!constrained[i]) {
                const double old = current[i];
                const double next = omega == 1 ? linear[i] : ::fma(omega, linear[i] - old, old);
                current[i] = next;
                if (next != old) {
                    atomicExch(changed, 1);
                }
            }
        }
    }
} // namespace emberfield::kernels::system
