/** @file LocalBlockExecution.cu @brief GPU局部CSR提取、固定SOR/SSOR、Cholesky及正对角缩放。 */
#include <Numerics/LinearAlgebra/IterationValidation.cuh>
#include <Solver/Preconditioner/LocalBlockExecution.cuh>
#include <cmath>
#include <cstring>
#include <cub/device/device_scan.cuh>
#include <limits>

namespace emberfield::preconditioner::detail {
    namespace {
        /** @brief 检查CUDA调用。@param s 状态。@pre 无。@note 无返回值。@code check(cudaGetLastError()); @endcode */
        void check(cudaError_t s) {
            if (s != cudaSuccess) {
                throw CudaError(s, "Local block execution");
            }
        }
        /** @brief 避免不同有符号同宽索引类型间的指针别名。@param p 索引数组。@param i 位置。
         * @param wide 64位标记。@pre 合法地址。@return 无符号索引值。@code auto j=indexAt(p,k,true); @endcode */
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
        /** @brief 计算有界网格大小。@param n 工作项数。@pre n正。@return blocks。
         * @code auto g=grid(n); @endcode */
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
        /** @brief 清除复用状态。@param p 状态。@pre 当前设备正确。@note 无返回值。@code reset(status); @endcode */
        void reset(int* p) { check(cudaMemset(p, 0, sizeof(int))); }
        /** @brief 同步并读取状态。@param p 状态。@pre 当前设备正确。@return 状态值。@code auto s=read(status); @endcode
         */
        int read(const int* p) {
            check(cudaGetLastError());
            int s{};
            check(cudaMemcpy(&s, p, sizeof(s), cudaMemcpyDeviceToHost));
            return s;
        }
        /** @brief 提取对角，可选择正值约束。@tparam T 标量。@param n 行数。@param rp 偏移。
         * @param ci 列号。@param av 数值。@param wide 宽索引。@param inv 逆对角输出。
         * @param positive 是否要求正。@param status 状态。@pre 规范有限CSR。@note 无返回值。
         * @code diagonalKernel<<<g,128>>>(n,rp,ci,av,false,d,true,status); @endcode */
        template <linalg::Scalar T>
        __global__ void diagonalKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inv,
                                       bool positive, int* status) {
            for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += std::size_t(gridDim.x) * blockDim.x) {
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
        /** @brief 并行对角缩放。@tparam T 标量。@param n 长度。@param inv 逆对角。
         * @param rhs 输入。@param out 输出。@param status 状态。@pre 地址合法。@note 无返回值。
         * @code scaleKernel<<<g,128>>>(n,d,r,z,s); @endcode */
        template <linalg::Scalar T>
        __global__ void scaleKernel(std::size_t n, const T* inv, const T* rhs, T* out, int* status) {
            for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += std::size_t(gridDim.x) * blockDim.x) {
                const T v = inv[i] * rhs[i];
                out[i] = v;
                if (!isfinite(rhs[i]) || !isfinite(v)) {
                    atomicExch(status, 1);
                }
            }
        }
        /** @brief 验证完整矩阵数值对称性，缺失转置项按零处理。@tparam T 标量。
         * @param n 行数。@param rp 偏移。@param ci 列号。@param av 数值。@param wide 宽索引。
         * @param status 状态。@pre 规范有限方阵。@note 无返回值。
         * @code symmetryKernel<<<g,128>>>(n,rp,ci,av,false,s); @endcode */
        template <linalg::Scalar T>
        __global__ void symmetryKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide,
                                       int* status) {
            for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                 i += std::size_t(gridDim.x) * blockDim.x) {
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
        /** @brief 每线程一块计数局部非零。@param q 块数。@param blocks 分界。@param rp 原偏移。
         * @param ci 列号。@param wide 索引宽度。@param counts 行计数，首项为零。
         * @pre 地址有效。@note 无返回值。@code countKernel<<<g,128>>>(q,b,rp,ci,w,c); @endcode */
        __global__ void countKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, bool wide,
                                    std::size_t* counts) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                counts[0] = 0;
            }
            for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q;
                 b += std::size_t(gridDim.x) * blockDim.x) {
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
        /** @brief 按规范原行序填充局部CSR。@tparam T 标量。@param q 块数。@param blocks 分界。
         * @param rp 原偏移。@param ci 原列号。@param av 原数值。@param wide 索引宽度。
         * @param localRp 局部偏移。@param localCi 块内列号输出。@param localAv 数值输出。
         * @pre 已计数并扫描。@note 无返回值。@code fillKernel<<<g,128>>>(q,b,rp,ci,av,w,p,c,v); @endcode */
        template <linalg::Scalar T>
        __global__ void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci,
                                   const T* av, bool wide, const std::size_t* localRp, std::size_t* localCi,
                                   T* localAv) {
            for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q;
                 b += std::size_t(gridDim.x) * blockDim.x) {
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
        /** @brief 分解每个局部SPD块，下三角因子行主序保存。@tparam T 标量。
         * @param q 块数。@param blocks 分界。@param fp 稠密块偏移。@param rp 局部偏移。
         * @param ci 局部列号。@param av 局部数值。@param factor 因子输出。@param status 状态。
         * @pre 数值对称正对角，未必正定。@note 无返回值。@code factorKernel<<<g,128>>>(q,b,fp,rp,ci,av,f,s); @endcode
         */
        template <linalg::Scalar T>
        __global__ void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp,
                                     const std::size_t* rp, const std::size_t* ci, const T* av, T* factor,
                                     int* status) {
            for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q;
                 b += std::size_t(gridDim.x) * blockDim.x) {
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
        /** @brief 每线程块内固定顺序求解，不读取邻块解。@tparam T 标量。
         * @param q 块数。@param blocks 分界。@param rp 局部偏移。@param ci 局部列号。
         * @param av 局部数值。@param inv 逆对角。@param fp 因子偏移，可空。@param factor 因子，可空。
         * @param action 动作。@param omega 因子。@param sweeps 固定扫描数。@param rhs 输入。
         * @param z 输出。@param aux 辅助向量。@param status 状态。@pre 状态成功建立。
         * @note 无返回值。@code solveKernel<<<g,128>>>(q,b,rp,ci,av,d,fp,f,a,w,s,r,z,y,e); @endcode */
        template <linalg::Scalar T>
        __global__ void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp,
                                    const std::size_t* ci, const T* av, const T* inv, const std::size_t* fp,
                                    const T* factor, BlockAction action, T omega, int sweeps, const T* rhs, T* z,
                                    T* aux, int* status) {
            for (std::size_t b = blockIdx.x * blockDim.x + threadIdx.x; b < q;
                 b += std::size_t(gridDim.x) * blockDim.x) {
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
    } // namespace

    template <linalg::Scalar T>
    void positiveDiagonal(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inverse,
                          int* status) {
        reset(status);
        diagonalKernel<<<grid(n), 128>>>(n, rp, ci, av, wide, inverse, true, status);
        if (read(status)) {
            throw std::invalid_argument("Preconditioner requires positive finite diagonal and reciprocal");
        }
    }
    template <linalg::Scalar T>
    void applyDiagonal(std::size_t n, const T* inverse, const T* rhs, T* result, int* status) {
        reset(status);
        scaleKernel<<<grid(n), 128>>>(n, inverse, rhs, result, status);
        if (read(status)) {
            throw std::runtime_error("Nonfinite diagonal preconditioner input or result");
        }
    }
    /** @brief 独占块布局及缓存，所有数组与device绑定。@code Impl state; @endcode */
    template <linalg::Scalar T>
    struct LocalBlockExecution<T>::Impl {
        std::size_t rows_{}, blocks_{}; ///< 全局行数与局部块数。
        int device_{}; ///< 所属设备。
        BlockAction action_{}; ///< 固定局部动作。
        T omega_{}; ///< 固定松弛因子。
        int sweeps_{}; ///< 固定SOR轮数。
        CudaBuffer<std::size_t> boundaries_, offsets_, columns_, factorOffsets_; ///< 局部块分界、CSR及稠密因子偏移。
        CudaBuffer<T> values_, factor_; ///< 局部数值与可选Cholesky因子。
        CudaBuffer<int> status_; ///< 复用设备状态。
        Vector<T> inverse_, rhs_, solution_, auxiliary_; ///< 逆对角与固定执行缓存。
    };
    template <linalg::Scalar T>
    LocalBlockExecution<T>::LocalBlockExecution(std::size_t n, std::size_t nz, const void* rp, const void* ci,
                                                const T* av, bool wide, std::span<const std::size_t> boundaries,
                                                BlockAction action, T omega, int sweeps, std::size_t budget) :
        impl_(std::make_unique<Impl>()) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::setup", NvtxColor::Magenta);
        auto& s = *impl_;
        s.rows_ = n;
        s.blocks_ = boundaries.size() - 1;
        s.action_ = action;
        s.omega_ = omega;
        s.sweeps_ = sweeps;
        check(cudaGetDevice(&s.device_));
        // CUB的此处计数接口明确限制int；宽索引仍不窄化，超范围在构建前显式拒绝。
        if (n >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("Local block scan exceeds item limit");
        }
        std::size_t bytes = 0;
        const auto account = [&](std::size_t count, std::size_t item) {
            const auto add = emberfield::detail::checkedProduct(count, item);
            if (add > budget || bytes > budget - add) {
                throw std::length_error("Block preconditioner exceeds device budget");
            }
            bytes += add;
        };
        account(n + 1, wide ? 8 : 4);
        account(nz, (wide ? 8 : 4) + sizeof(T));
        account(boundaries.size(), sizeof(std::size_t));
        account(n + 1, sizeof(std::size_t));
        account(n, sizeof(T) * 4);
        account(1, sizeof(int));
        std::size_t tempBytes{};
        check(cub::DeviceScan::InclusiveSum(nullptr, tempBytes, static_cast<std::size_t*>(nullptr),
                                            static_cast<std::size_t*>(nullptr), static_cast<int>(n + 1)));
        account(tempBytes, 1);
        s.boundaries_ = CudaBuffer<std::size_t>(boundaries);
        s.offsets_ = CudaBuffer<std::size_t>(n + 1);
        s.status_ = CudaBuffer<int>(1);
        s.inverse_ = Vector<T>(n);
        s.rhs_ = Vector<T>(n);
        s.solution_ = Vector<T>(n);
        s.auxiliary_ = Vector<T>(n);
        reset(s.status_.deviceData());
        diagonalKernel<<<grid(n), 128>>>(n, rp, ci, av, wide, s.inverse_.deviceData(),
                                         action == BlockAction::Ssor || action == BlockAction::Cholesky,
                                         s.status_.deviceData());
        if (read(s.status_.deviceData())) {
            throw std::invalid_argument("Missing, zero, nonfinite or incompatible diagonal");
        }
        if (action == BlockAction::Ssor || action == BlockAction::Cholesky) {
            reset(s.status_.deviceData());
            symmetryKernel<<<grid(n), 128>>>(n, rp, ci, av, wide, s.status_.deviceData());
            if (read(s.status_.deviceData())) {
                throw std::invalid_argument("Symmetric block action requires numerically symmetric input");
            }
        }
        {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::extract", NvtxColor::Cyan);
            CudaBuffer<unsigned char> temp(tempBytes);
            countKernel<<<grid(s.blocks_), 128>>>(s.blocks_, s.boundaries_.deviceData(), rp, ci, wide,
                                                  s.offsets_.deviceData());
            check(cudaGetLastError());
            check(cub::DeviceScan::InclusiveSum(temp.deviceData(), tempBytes, s.offsets_.deviceData(),
                                                s.offsets_.deviceData(), static_cast<int>(n + 1)));
            std::size_t localNz{};
            check(cudaMemcpy(&localNz, s.offsets_.deviceData() + n, sizeof(localNz), cudaMemcpyDeviceToHost));
            account(localNz, sizeof(std::size_t) + sizeof(T));
            s.columns_ = CudaBuffer<std::size_t>(localNz);
            s.values_ = CudaBuffer<T>(localNz);
            fillKernel<<<grid(s.blocks_), 128>>>(s.blocks_, s.boundaries_.deviceData(), rp, ci, av, wide,
                                                 s.offsets_.deviceData(), s.columns_.deviceData(),
                                                 s.values_.deviceData());
            check(cudaGetLastError());
            check(cudaStreamSynchronize(nullptr));
        }
        if (action == BlockAction::Cholesky) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::factor", NvtxColor::Magenta);
            std::vector<std::size_t> fp{0};
            for (std::size_t b = 0; b < s.blocks_; ++b) {
                const auto size = boundaries[b + 1] - boundaries[b],
                           count = emberfield::detail::checkedProduct(size, size);
                if (count > std::numeric_limits<std::size_t>::max() - fp.back()) {
                    throw std::length_error("Factor offset overflow");
                }
                fp.push_back(fp.back() + count);
            }
            account(fp.size(), sizeof(std::size_t));
            account(fp.back(), sizeof(T));
            s.factorOffsets_ = CudaBuffer<std::size_t>(fp);
            s.factor_ = CudaBuffer<T>(fp.back());
            reset(s.status_.deviceData());
            factorKernel<<<grid(s.blocks_), 128>>>(
                s.blocks_, s.boundaries_.deviceData(), s.factorOffsets_.deviceData(), s.offsets_.deviceData(),
                s.columns_.deviceData(), s.values_.deviceData(), s.factor_.deviceData(), s.status_.deviceData());
            if (read(s.status_.deviceData())) {
                throw std::invalid_argument("Local Cholesky has nonpositive or nonfinite pivot");
            }
        }
    }
    template <linalg::Scalar T>
    LocalBlockExecution<T>::~LocalBlockExecution() = default;
    template <linalg::Scalar T>
    void LocalBlockExecution<T>::apply(const Vector<T>& rhs, Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::apply", NvtxColor::Magenta);
        auto& s = *impl_;
        iteration::validateVectors(s.rows_, s.device_, rhs, x);
        linalg::detail::OperationScope scope(s.device_);
        s.rhs_.copyDataFrom(rhs);
        reset(s.status_.deviceData());
        {
            EMBERFIELD_NVTX_SCOPE("emberfield::LocalBlockExecution::localSweep");
            solveKernel<<<grid(s.blocks_), 128>>>(
                s.blocks_, s.boundaries_.deviceData(), s.offsets_.deviceData(), s.columns_.deviceData(),
                s.values_.deviceData(), s.inverse_.deviceData(), s.factorOffsets_.deviceData(), s.factor_.deviceData(),
                s.action_, s.omega_, s.sweeps_, s.rhs_.deviceData(), s.solution_.deviceData(),
                s.auxiliary_.deviceData(), s.status_.deviceData());
        }
        if (read(s.status_.deviceData())) {
            throw std::runtime_error("Nonfinite local preconditioner input or result");
        }
        x.copyDataFrom(s.solution_);
    }
    template class LocalBlockExecution<float>;
    template class LocalBlockExecution<double>;
    template void positiveDiagonal<float>(std::size_t, const void*, const void*, const float*, bool, float*, int*);
    template void positiveDiagonal<double>(std::size_t, const void*, const void*, const double*, bool, double*, int*);
    template void applyDiagonal<float>(std::size_t, const float*, const float*, float*, int*);
    template void applyDiagonal<double>(std::size_t, const double*, const double*, double*, int*);
} // namespace emberfield::preconditioner::detail
