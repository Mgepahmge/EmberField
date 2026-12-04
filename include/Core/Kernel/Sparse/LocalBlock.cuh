/**
 * @file include/Core/Kernel/Sparse/LocalBlock.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现局部块提取及分块松弛、分解和求解 kernel。
 *
 * @details 提供局部预条件的设备准备与应用。先从完整 CSR 检查对角及对称性，再按连续分块统计并填充块内 CSR。选用 Cholesky
 * 时另行建立稠密局部因子。应用阶段在每个块内串行进行松弛或三角求解，块之间并行。
 */
/**
 * @namespace emberfield::kernels::local
 * @brief 提取和计算局部行块预条件数据。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::kernels::local {
    using preconditioner::detail::BlockAction;
    /*!
     * @brief 从原始设备缓冲读取一个 32 位或 64 位 CSR 索引。
     *
     * @details 按索引宽度移动 4 或 8 字节并复制到对应的有符号整数，再转换为 size_t。调用者保证索引非负且可由 size_t
     * 表示。
     *
     * @param[in] p 设备结构数组首地址。
     * @param[in] i 要读取的元素位置。
     * @param[in] wide 为真时读取 int64_t，否则读取 int32_t。
     * @return 转换后的索引。
     */
    __device__ std::size_t indexAt(const void* p, std::size_t i, bool wide) {
        if (wide) {
            std::int64_t v;
            memcpy(&v, static_cast<const unsigned char*>(p) + i * 8, 8);
            return static_cast<std::size_t>(v);
        }
        std::int32_t v;
        memcpy(&v, static_cast<const unsigned char*>(p) + i * 4, 4);
        return static_cast<std::size_t>(v);
    }

    /*!
     * @brief 提取各行对角倒数，并记录不适合局部预条件的行。
     *
     * @details 线程以网格步长分配全局行，并扫描行内列号查找 i。对角候选从零开始，缺失对角与显式零对角都会失败。若
     * positive 为真，还要求对角严格为正。除法在 T
     * 中执行，倒数非有限也会失败。每行仍写出倒数，调用方在使用数组前检查状态。
     *
     * @tparam T 设备系数和向量的实数精度。
     * @param[in] n 全局行数。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 与列号同序的系数。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[out] inv 长度为 n 的倒数输出。
     * @param[in] positive 是否额外要求严格正对角。
     * @param[in,out] status 预先清零的设备状态字，错误时为 1。
     * @pre 输入为设备规范 CSR，输出和状态区独立。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void diagonalKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inv,
                                   bool positive, int* status) {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
            T d = 0;
            for (auto k = indexAt(rp, i, wide); k < indexAt(rp, i + 1, wide); ++k) {
                if (indexAt(ci, k, wide) == i) {
                    d = av[k];
                }
            }
            const T inverse = T(1) / d;
            if (!isfinite(d) || d == 0 || (positive && d <= 0) || !isfinite(inverse)) {
                atomicExch(status, 1);
            }
            inv[i] = inverse;
        }
    }

    /*!
     * @brief 用已准备的逆对角逐点缩放局部右端。
     *
     * @details 线程以网格步长逐项计算 inv[i]*rhs[i]，覆盖输出。右端或乘积非有限时将状态原子置
     * 1，其余位置继续计算。该路径为 O(n)，只访问连续向量，不需要扫描稀疏结构。
     *
     * @tparam T 设备向量的实数精度。
     * @param[in] n 分量数。
     * @param[in] inv 已验证的逆对角。
     * @param[in] rhs 输入右端项。
     * @param[out] out 长度为 n 的结果。
     * @param[in,out] status 预先清零的设备状态字。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void scaleKernel(std::size_t n, const T* inv, const T* rhs, T* out, int* status) {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
            const T v = inv[i] * rhs[i];
            out[i] = v;
            if (!isfinite(rhs[i]) || !isfinite(v)) {
                atomicExch(status, 1);
            }
        }
    }

    /*!
     * @brief 在规范 CSR 中逐项检查显式系数的转置值。
     *
     * @details 为对称局部动作检查系数矩阵，利用已有行内列序定位转置项。
     *
     * @par 搜索与比较
     * 以行分配线程。对 A_ij，在第 j 行的升序列号中二分查找 i。缺失转置槽时取零，再与 A_ij
     * 作精确浮点比较。例如显式零可与缺失的转置槽相容，非零项必须有相等的对应值。任一不等通过原子状态报告。检查涵盖输入的完整矩阵，包含局部块以外的耦合。
     *
     * @par 输入条件
     * 行内列号排序、索引范围和有限系数由上层准备保证。正定性由对应算法分别检查或要求，本入口检查逐槽数值对称。设 r_max
     * 为最大行长，遍历和查找成本为 O(n+nnz*log(1+r_max))。
     *
     * @tparam T 设备矩阵的实数精度。
     * @param[in] n 全局矩阵阶数。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 原 CSR 系数。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[in,out] status 预先清零的设备状态，不对称时置为 1。
     * @pre 设备输入为列严格升序的规范方阵。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void symmetryKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, int* status) {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
            for (auto k = indexAt(rp, i, wide); k < indexAt(rp, i + 1, wide); ++k) {
                const auto j = indexAt(ci, k, wide);
                auto lo = indexAt(rp, j, wide), hi = indexAt(rp, j + 1, wide);
                const auto end = hi;
                while (lo < hi) {
                    const auto m = lo + (hi - lo) / 2;
                    if (indexAt(ci, m, wide) < i) {
                        lo = m + 1;
                    }
                    else {
                        hi = m;
                    }
                }
                const T transpose = lo < end && indexAt(ci, lo, wide) == i ? av[lo] : T(0);
                if (av[k] != transpose) {
                    atomicExch(status, 1);
                }
            }
        }
    }

    /*!
     * @brief 统计每个全局行在其连续块内保留的条目数。
     *
     * @details 一个线程依次扫描某个块的所有全局行。若第 i 行的列属于块的半开区间 [begin,end)，则计入
     * counts[i+1]。首个线程设置 counts[0]=0。调用方对 n+1
     * 项作包含式扫描，以得到行首偏移和末项局部存储总量。每行恰属于一个块时，计数写入互异，工作量为 O(n+nnz)。
     *
     * @par 偏移示例
     * 设三行分别保留 2、1、1 项，计数数组写成 {0,2,1,1}。
     * 包含式扫描得到 {0,2,3,4}，于是第二行从槽 2 开始，
     * 总共需要 4 项列和数值存储。fillKernel 消费这组扫描结果。
     *
     * @param[in] q 局部块数。
     * @param[in] blocks 长度为 q+1 的连续块边界，首末值为 0 和 n。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[out] counts 长度为 n+1 的设备计数数组。
     * @pre 块区间严格递增，覆盖全部行，原矩阵为方阵且 CSR 结构有效。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void countKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, bool wide,
                                std::size_t* counts) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            counts[0] = 0;
        }
        for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q; b += std::size_t(gridDim.x) * blockDim.x) {
            const auto begin = blocks[b], end = blocks[b + 1];
            for (auto i = begin; i < end; ++i) {
                std::size_t c = 0;
                for (auto k = indexAt(rp, i, wide); k < indexAt(rp, i + 1, wide); ++k) {
                    auto j = indexAt(ci, k, wide);
                    if (j >= begin && j < end) {
                        ++c;
                    }
                }
                counts[i + 1] = c;
            }
        }
    }

    /*!
     * @brief 按扫描偏移复制块内条目，并把列号换成块内编号。
     *
     * @details 每线程处理一个块，在第 i 行从 localRp[i] 开始，按原 CSR 顺序过滤列号。保留项写列 j-begin
     * 及原系数，被过滤的块外耦合留在完整矩阵中供外层残差计算。行偏移按全局行编号组织，列号则相对于本块起点。计数和填充必须借用同一结构及分块，保证各行准确写满预分配区间。
     *
     * @tparam T 原矩阵及局部数值的实数精度。
     * @param[in] q 块数。
     * @param[in] blocks 连续块边界。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 原 CSR 数值。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[in] localRp 由 countKernel 计数经包含式扫描得到的局部行偏移。
     * @param[out] localCi 局部列下标输出。
     * @param[out] localAv 与局部列同序的系数输出。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const T* av,
                               bool wide, const std::size_t* localRp, std::size_t* localCi, T* localAv) {
        for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q; b += std::size_t(gridDim.x) * blockDim.x) {
            const auto begin = blocks[b], end = blocks[b + 1];
            for (auto i = begin; i < end; ++i) {
                auto dest = localRp[i];
                for (auto k = indexAt(rp, i, wide); k < indexAt(rp, i + 1, wide); ++k) {
                    const auto j = indexAt(ci, k, wide);
                    if (j >= begin && j < end) {
                        localCi[dest] = j - begin;
                        localAv[dest++] = av[k];
                    }
                }
            }
        }
    }

    /*!
     * @brief 逐块构造稠密、行主序的 Cholesky 下三角因子。
     *
     * @details 从块内 CSR 建立可跨应用复用的稠密因子。
     *
     * @par 从局部 CSR 取数
     * 不同块由不同线程处理，一个线程串行分解整个块。先将 fp[b] 指定的 s*s 项因子区清零，再将块内 CSR
     * 中局部列号不大于当前局部行号的系数写入下三角。缺省槽保留零，块外系数不参与分解。
     *
     * @par 逐列原位分解
     * 1. 取第 k 个对角，减去该行前 k 个因子元素的平方和。检查更新后的主元有限且严格为正。
     * 2. 主元开平方得到 L_kk。对后续每行，从原系数减去该行与主元行已完成部分的内积，再除以 L_kk，写回 L_ik。
     * 3. 如主元非法，立即退出该块的分解。若新列某项非有限，完成当前列循环后停止后续列，两种情况都将共享状态置 1。
     *
     * @par 开销与复用
     * 存储为各块阶数平方之和，分解工作量为各块阶数立方之和。成功后因子可供多次求解复用。失败时局部因子可能部分写入，须由调用层拒绝候选。
     *
     * @tparam T 分解使用的实数精度。
     * @param[in] q 块数。
     * @param[in] blocks 全局连续行块边界。
     * @param[in] fp 各块稠密因子在输出中的偏移。
     * @param[in] rp 按全局行组织的局部 CSR 偏移。
     * @param[in] ci 块内列号。
     * @param[in] av 与 ci 同序的块内数值。
     * @param[out] factor 各块的稠密下三角因子缓冲区。
     * @param[in,out] status 预先清零的设备状态，失败时置为 1。
     * @pre 输入局部块来自已验证的对称矩阵，各因子区间互异且足够容纳本块平方项。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                                 const std::size_t* ci, const T* av, T* factor, int* status) {
        for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q; b += std::size_t(gridDim.x) * blockDim.x) {
            const auto begin = blocks[b], size = blocks[b + 1] - begin;
            T* f = factor + fp[b];
            for (std::size_t k = 0; k < size * size; ++k) {
                f[k] = 0;
            }
            for (std::size_t i = 0; i < size; ++i) {
                for (auto k = rp[begin + i]; k < rp[begin + i + 1]; ++k) {
                    if (ci[k] <= i) {
                        f[i * size + ci[k]] = av[k];
                    }
                }
            }
            bool valid = true;
            for (std::size_t k = 0; k < size && valid; ++k) {
                T pivot = f[k * size + k];
                for (std::size_t j = 0; j < k; ++j) {
                    pivot -= f[k * size + j] * f[k * size + j];
                }
                if (!isfinite(pivot) || pivot <= 0) {
                    atomicExch(status, 1);
                    valid = false;
                    break;
                }
                f[k * size + k] = sqrt(pivot);
                for (auto i = k + 1; i < size; ++i) {
                    T v = f[i * size + k];
                    for (std::size_t j = 0; j < k; ++j) {
                        v -= f[i * size + j] * f[k * size + j];
                    }
                    v /= f[k * size + k];
                    f[i * size + k] = v;
                    if (!isfinite(v)) {
                        atomicExch(status, 1);
                        valid = false;
                    }
                }
            }
        }
    }

    /*!
     * @brief 按块并行应用 Cholesky、SSOR 或有向 SOR 的局部近似逆。
     *
     * @details 根据准备阶段保存的动作，将右端转换为各块独立的校正。
     *
     * @par 块并行与初始状态
     * 网格步长分配局部块，一个线程串行处理本块。每次从零初始化 z，逐项检查 rhs。各块只读本块数据并写各自的 z 及 aux
     * 区间，因此块间无迭代同步。块外耦合由使用全矩阵的上层残差更新体现。
     *
     * @par 局部求解分支
     * - Cholesky 从 factor+fp[b] 读取准备成功的下三角 L，先正序解 L*y=rhs 写 aux，再逆序解 Lᵀ*z=y 写 z。
     * - SSOR 令 A_b=D+L+U，L 与 U 为严格三角部分。正序解 (D+ωL)y=rhs 写 aux，逆序用 aux/inv 构造 D*y 并解
     * (D+ωU)z=D*y，最后按 ω(2−ω) 缩放 z。该分支依次执行一次前代与回代。
     * - 有向 SOR 扫描 sweeps 轮。BackwardSor 逆序逐行，其余 SOR 路径正序。每行用当前 z
     * 的块内非对角分量扣除耦合，从而立即使用该轮先访问行的新值。以 z_i←(1−ω)z_i+ω*inv_i*(rhs_i−Σ A_ij*z_j)
     * 更新。零轮时保留初始零结果。
     *
     * @par 工作区、状态与开销
     * 扫掠后逐项检查 z 的有限性。非有限右端或最终解把状态置 1，其他块继续执行。求解出口不根据状态撤回写入，调用者在读取
     * z 前检查标志。Cholesky 每块工作量为 O(s²)，SSOR 与本块条目数及行数线性相关，有向 SOR 扫掠成本随轮数线性增长。aux
     * 只在三角求解路径使用。
     *
     * @par 扫掠方向示例
     * 对两行块，从零出发做一次正向 SOR 时，第二行立即使用已经更新的第一行结果。
     * 反向 SOR 则先更新第二行，第一行随后读取新的第二行结果。
     * 重复扫掠沿用同次调用刚计算的 z，跨调用从零重新开始。
     *
     * @tparam T 局部计算与工作向量的实数精度。
     * @param[in] q 局部块数。
     * @param[in] blocks 全局连续块边界。
     * @param[in] rp 按全局行存放的局部 CSR 偏移。
     * @param[in] ci 相对本块首行的列号。
     * @param[in] av 与列号同序的块内系数。
     * @param[in] inv 对应全局行的逆对角，供松弛路径使用。
     * @param[in] fp Cholesky 因子偏移，供该分支使用。
     * @param[in] factor 已验证的局部 Cholesky 因子。
     * @param[in] action 选择局部计算分支。
     * @param[in] omega SOR 和 SSOR 的松弛因子。
     * @param[in] sweeps 有向 SOR 的扫描轮数。
     * @param[in] rhs 设备右端。
     * @param[out] z 按全局行保存局部求解结果。
     * @param[out] aux 前代中间量缓冲，Cholesky 或 SSOR 路径写入。
     * @param[in,out] status 清零的设备状态字。
     * @pre 块结构、逆对角或因子由相应准备过程验证，写入区互异且与输入无交叠。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                                const T* av, const T* inv, const std::size_t* fp, const T* factor, BlockAction action,
                                T omega, int sweeps, const T* rhs, T* z, T* aux, int* status) {
        for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q; b += std::size_t(gridDim.x) * blockDim.x) {
            const auto begin = blocks[b], end = blocks[b + 1], size = end - begin;
            for (auto i = begin; i < end; ++i) {
                z[i] = 0;
                if (!isfinite(rhs[i])) {
                    atomicExch(status, 1);
                }
            }
            if (action == BlockAction::Cholesky) {
                const auto* f = factor + fp[b];
                for (std::size_t i = 0; i < size; ++i) {
                    T v = rhs[begin + i];
                    for (std::size_t j = 0; j < i; ++j) {
                        v -= f[i * size + j] * aux[begin + j];
                    }
                    aux[begin + i] = v / f[i * size + i];
                }
                for (auto i = size; i-- > 0;) {
                    T v = aux[begin + i];
                    for (auto j = i + 1; j < size; ++j) {
                        v -= f[j * size + i] * z[begin + j];
                    }
                    z[begin + i] = v / f[i * size + i];
                }
            }
            else if (action == BlockAction::Ssor) {
                for (auto i = begin; i < end; ++i) {
                    T v = rhs[i];
                    for (auto k = rp[i]; k < rp[i + 1]; ++k) {
                        if (ci[k] < i - begin) {
                            v -= omega * av[k] * aux[begin + ci[k]];
                        }
                    }
                    aux[i] = v * inv[i];
                }
                for (auto i = end; i-- > begin;) {
                    T v = aux[i] / inv[i];
                    for (auto k = rp[i]; k < rp[i + 1]; ++k) {
                        if (ci[k] > i - begin) {
                            v -= omega * av[k] * z[begin + ci[k]];
                        }
                    }
                    z[i] = v * inv[i];
                }
                for (auto i = begin; i < end; ++i) {
                    z[i] *= omega * (T(2) - omega);
                }
            }
            else {
                for (int s = 0; s < sweeps; ++s) {
                    for (std::size_t row = 0; row < size; ++row) {
                        const auto i = action == BlockAction::BackwardSor ? end - 1 - row : begin + row;
                        T v = rhs[i];
                        for (auto k = rp[i]; k < rp[i + 1]; ++k) {
                            if (ci[k] != i - begin) {
                                v -= av[k] * z[begin + ci[k]];
                            }
                        }
                        z[i] = (T(1) - omega) * z[i] + omega * v * inv[i];
                    }
                }
            }
            for (auto i = begin; i < end; ++i) {
                if (!isfinite(z[i])) {
                    atomicExch(status, 1);
                }
            }
        }
    }
} // namespace emberfield::kernels::local
