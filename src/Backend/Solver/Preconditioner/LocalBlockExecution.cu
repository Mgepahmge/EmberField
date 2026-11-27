/**
 * @file src/Backend/Solver/Preconditioner/LocalBlockExecution.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief GPU局部CSR提取、固定SOR/SSOR、Cholesky及正对角缩放。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */

/**
 * @namespace emberfield::preconditioner::detail
 * @brief 准备并执行局部预条件内部资源和算法。
 */

#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/LocalBlockExecution.cuh>
#include <Core/Operators/Reduction/Primitives.cuh>
#include <Core/Operators/Sparse/LocalBlock.cuh>
#include <cmath>
#include <cstring>
#include <limits>

namespace emberfield::preconditioner::detail {
    namespace {
        /*!
         * @brief 检查CUDA调用。
         * @param[in] s 状态。
         * @pre 无。
         * @note 无返回值。
         * @code
         * check(cudaGetLastError());
         * @endcode
         */
        void check(cudaError_t s) {
            if (s != cudaSuccess) {
                throw CudaError(s, "Local block execution");
            }
        }


        /*!
         * @brief 清除复用状态。


         * @param[in] p 状态。


         * @pre 当前设备正确。


         * @note 无返回值。


         * @code
         * reset(status);
         * @endcode
         */
        void reset(int* p) { check(cudaMemset(p, 0, sizeof(int))); }
        /*!
         * @brief 同步并读取状态。
         * @param[in] p 状态。
         * @pre 当前设备正确。
         * @return 状态值。
         * @code
         * auto s=read(status);
         * @endcode
         */
        int read(const int* p) {
            check(cudaGetLastError());
            int s{};
            check(cudaMemcpy(&s, p, sizeof(s), cudaMemcpyDeviceToHost));
            return s;
        }


    } // namespace

    template <linalg::Scalar T>
    void positiveDiagonal(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inverse,
                          int* status) {
        reset(status);
        operators::local::diagonalKernel(n, rp, ci, av, wide, inverse, true, status);
        if (read(status)) {
            throw std::invalid_argument("Preconditioner requires positive finite diagonal and reciprocal");
        }
    }
    template <linalg::Scalar T>
    void applyDiagonal(std::size_t n, const T* inverse, const T* rhs, T* result, int* status) {
        reset(status);
        operators::local::scaleKernel(n, inverse, rhs, result, status);
        if (read(status)) {
            throw std::runtime_error("Nonfinite diagonal preconditioner input or result");
        }
    }
    /**
     * @brief 独占块布局及缓存，所有数组与device绑定。
     * @code
     * Impl state;
     * @endcode
     */
    template <linalg::Scalar T>
    struct LocalBlockExecution<T>::Impl {
        std::size_t rows_{}, //!< 全局自由度数。
            blocks_{}; //!< 划分所得局部块数。
        int device_{}; //!< 所属设备。
        BlockAction action_{}; //!< 固定局部动作。
        T omega_{}; //!< 固定松弛因子。
        int sweeps_{}; //!< 固定SOR轮数。
        CudaBuffer<std::size_t> boundaries_, //!< 各局部块的行边界。
            offsets_, //!< 局部 CSR 行偏移。
            columns_, //!< 局部 CSR 列索引。
            factorOffsets_; //!< 稠密块在因子存储中的偏移。
        CudaBuffer<T> values_, //!< 局部块的 CSR 数值。
            factor_; //!< 可选 Cholesky 因子。
        CudaBuffer<int> status_; //!< 复用设备状态。
        Vector<T> inverse_, //!< 对应行的逆对角。
            rhs_, //!< 内部右端项缓存。
            solution_, //!< 内部局部解缓存。
            auxiliary_; //!< 执行期间的辅助向量。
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
        check(operators::reduction::inclusiveSum(nullptr, tempBytes, static_cast<std::size_t*>(nullptr),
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
        operators::local::diagonalKernel(n, rp, ci, av, wide, s.inverse_.deviceData(),
                                         action == BlockAction::Ssor || action == BlockAction::Cholesky,
                                         s.status_.deviceData());
        if (read(s.status_.deviceData())) {
            throw std::invalid_argument("Missing, zero, nonfinite or incompatible diagonal");
        }
        if (action == BlockAction::Ssor || action == BlockAction::Cholesky) {
            reset(s.status_.deviceData());
            operators::local::symmetryKernel(n, rp, ci, av, wide, s.status_.deviceData());
            if (read(s.status_.deviceData())) {
                throw std::invalid_argument("Symmetric block action requires numerically symmetric input");
            }
        }
        {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::extract", NvtxColor::Cyan);
            CudaBuffer<unsigned char> temp(tempBytes);
            operators::local::countKernel(s.blocks_, s.boundaries_.deviceData(), rp, ci, wide, s.offsets_.deviceData());
            check(cudaGetLastError());
            check(operators::reduction::inclusiveSum(temp.deviceData(), tempBytes, s.offsets_.deviceData(),
                                                     s.offsets_.deviceData(), static_cast<int>(n + 1)));
            std::size_t localNz{};
            check(cudaMemcpy(&localNz, s.offsets_.deviceData() + n, sizeof(localNz), cudaMemcpyDeviceToHost));
            account(localNz, sizeof(std::size_t) + sizeof(T));
            s.columns_ = CudaBuffer<std::size_t>(localNz);
            s.values_ = CudaBuffer<T>(localNz);
            operators::local::fillKernel(s.blocks_, s.boundaries_.deviceData(), rp, ci, av, wide,
                                         s.offsets_.deviceData(), s.columns_.deviceData(), s.values_.deviceData());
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
            operators::local::factorKernel(s.blocks_, s.boundaries_.deviceData(), s.factorOffsets_.deviceData(),
                                           s.offsets_.deviceData(), s.columns_.deviceData(), s.values_.deviceData(),
                                           s.factor_.deviceData(), s.status_.deviceData());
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
            operators::local::solveKernel(s.blocks_, s.boundaries_.deviceData(), s.offsets_.deviceData(),
                                          s.columns_.deviceData(), s.values_.deviceData(), s.inverse_.deviceData(),
                                          s.factorOffsets_.deviceData(), s.factor_.deviceData(), s.action_, s.omega_,
                                          s.sweeps_, s.rhs_.deviceData(), s.solution_.deviceData(),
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
