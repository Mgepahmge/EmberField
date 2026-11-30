/**
 * @file include/Core/Kernel/Sparse/LocalBlock.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现局部块提取及分块松弛、分解和求解 kernel。
 *
 * @details 提取阶段按连续块保留内部耦合；执行阶段线程在局部数据上按配置顺序扫描或使用块因子。反常数值通过状态标志传回。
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
     * @brief 避免不同有符号同宽索引类型间的指针别名。
     * @param[in] p 索引数组。
     * @param[in] i 位置。
     * @param[in] wide 64位标记。
     * @pre 合法地址。
     * @return 无符号索引值。
     * @code
     * auto j=indexAt(p,k,true);
     * @endcode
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
     * @brief 提取对角，可选择正值约束。
     *
     * @tparam T 标量。
     *
     * @param[in] n 行数。
     *
     * @param[in] rp 偏移。
     * @param[in] ci 列号。
     *
     * @param[in] av 数值。
     *
     * @param[in] wide 宽索引。
     *
     * @param[in] inv 逆对角输出。
     * @param[in] positive 是否要求正。
     *
     * @param[in] status 状态。
     *
     * @pre 规范有限CSR。
     *
     * @note 无返回值。
     * @code
     * diagonalKernel<<<g,128>>>(n,rp,ci,av,false,d,true,status);
     * @endcode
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
     * @brief 并行对角缩放。
     *
     * @tparam T 标量。
     *
     * @param[in] n 长度。
     *
     * @param[in] inv 逆对角。
     * @param[in] rhs 输入。
     *
     * @param[out] out 输出。
     *
     * @param[in] status 状态。
     *
     * @pre 地址合法。
     *
     * @note 无返回值。
     * @code
     * scaleKernel<<<g,128>>>(n,d,r,z,s);
     * @endcode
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
     * @brief 验证完整矩阵数值对称性，缺失转置项按零处理。
     *
     * @tparam T 标量。
     * @param[in] n 行数。
     *
     * @param[in] rp 偏移。
     *
     * @param[in] ci 列号。
     *
     * @param[in] av 数值。
     *
     * @param[in] wide 宽索引。
     * @param[in,out] status 状态。
     *
     * @pre 规范有限方阵。
     *
     * @note 无返回值。
     * @code
     * symmetryKernel<<<g,128>>>(n,rp,ci,av,false,s);
     * @endcode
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
     * @brief 每线程一块计数局部非零。
     *
     * @param[in] q 块数。
     *
     * @param[in] blocks 分界。
     *
     * @param[in] rp 原偏移。
     * @param[in] ci 列号。
     *
     * @param[in] wide 索引宽度。
     *
     * @param[in] counts 行计数，首项为零。
     * @pre 地址有效。
     *
     * @note 无返回值。
     *
     * @code
     * countKernel<<<g,128>>>(q,b,rp,ci,w,c);
     * @endcode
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
     * @brief 按规范原行序填充局部CSR。
     *
     * @tparam T 标量。
     *
     * @param[in] q 块数。
     *
     * @param[in] blocks 分界。
     * @param[in] rp 原偏移。
     *
     * @param[in] ci 原列号。
     *
     * @param[in] av 原数值。
     *
     * @param[in] wide 索引宽度。
     * @param[in] localRp 局部偏移。
     *
     * @param[in] localCi 块内列号输出。
     *
     * @param[in] localAv 数值输出。
     * @pre 已计数并扫描。
     *
     * @note 无返回值。
     *
     * @code
     * fillKernel<<<g,128>>>(q,b,rp,ci,av,w,p,c,v);
     * @endcode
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
     * @brief 分解每个局部SPD块，下三角因子行主序保存。
     *
     * @tparam T 标量。
     * @param[in] q 块数。
     *
     * @param[in] blocks 分界。
     *
     * @param[in] fp 稠密块偏移。
     *
     * @param[in] rp 局部偏移。
     * @param[in] ci 局部列号。
     *
     * @param[in] av 局部数值。
     *
     * @param[in] factor 因子输出。
     *
     * @param[in] status 状态。
     * @pre 数值对称正对角，未必正定。
     *
     * @note 无返回值。
     *
     * @code
     * factorKernel<<<g,128>>>(q,b,fp,rp,ci,av,f,s);
     * @endcode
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
     * @brief 每线程块内固定顺序求解，不读取邻块解。
     *
     * @tparam T 标量。
     * @param[in] q 块数。
     *
     * @param[in] blocks 分界。
     *
     * @param[in] rp 局部偏移。
     *
     * @param[in] ci 局部列号。
     * @param[in] av 局部数值。
     *
     * @param[in] inv 逆对角。
     *
     * @param[in] fp 因子偏移，可空。
     *
     * @param[in] factor 因子，可空。
     * @param[in] action 动作。
     *
     * @param[in] omega 因子。
     *
     * @param[in] sweeps 固定扫描数。
     *
     * @param[in] rhs 输入。
     * @param[out] z 输出。
     *
     * @param[in] aux 辅助向量。
     *
     * @param[in] status 状态。
     *
     * @pre 状态成功建立。
     * @note 无返回值。
     *
     * @code
     * solveKernel<<<g,128>>>(q,b,rp,ci,av,d,fp,f,a,w,s,r,z,y,e);
     * @endcode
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
