/**
 * @file src/Backend/Solver/LinearAlgebra/IterationContext.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现缓存句柄、SpMV 描述符及 Jacobi CUDA 更新内核。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */

/**
 * @namespace emberfield::linalg
 * @brief 提供向量、稀疏矩阵和稠密矩阵的线性代数接口。
 */

#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/LinearAlgebra/SpmvPlan.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <cmath>
#include <cublas_v2.h>
#include <cusparse.h>

namespace emberfield::linalg {
    /**
     * @brief 提供执行上下文的内部错误检查与 CUDA 内核。
     */
    namespace {
        /*!
         * @brief 检查库状态。
         * @tparam S 状态枚举。
         * @param[in] status 返回状态。
         * @pre 零表示成功。
         * @note 无返回值。
         * @code
         * check(cublasCreate(&handle));
         * @endcode
         */
        template <class S>
            requires std::is_enum_v<S>
        void check(S status) {
            if (static_cast<int>(status) != 0) {
                throw std::runtime_error("CUDA iteration library failure: " + std::to_string(static_cast<int>(status)));
            }
        }
    } // namespace

    /**
     * @brief 独占库资源及矩阵快照，释放时恢复调用方设备。
     * @code
     * IterationContext<double>::Impl state(matrix);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    struct IterationContext<T, I>::Impl {
        detail::SpmvPlan<T, I> spmv_; //!< 共享快照与独立稀疏执行资源。
        const CsrMatrix<T, I>& matrix_; //!< 借用spmv_拥有的矩阵，兼容旧只读接口。
        cublasHandle_t blas_{}; //!< 持久化BLAS句柄。
        int device_{}; //!< 资源所属设备。
        /*!
         * @brief 建立所有资源。
         * @param[in] matrix 输入。
         * @pre 当前设备正确。
         * @note 无返回值。
         * @code
         * Impl state(matrix);
         * @endcode
         */
        explicit Impl(detail::CanonicalCsrSnapshot<T, I> matrix) : spmv_(std::move(matrix)), matrix_(spmv_.matrix()) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationContext<T, I>::Impl::Impl",
                                        emberfield::NvtxColor::Cyan);
            check(cudaGetDevice(&device_));
            try {
                check(cublasCreate(&blas_));
                check(cublasSetMathMode(blas_, CUBLAS_PEDANTIC_MATH));
            }
            catch (...) {
                release();
                throw;
            }
        }
        /*!
         * @brief 释放句柄，无参数、无额外约束。
         * @note 无返回值。
         * @code
         * state.release();
         * @endcode
         */
        void release() noexcept {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationContext<T, I>::Impl::release",
                                        emberfield::NvtxColor::Cyan);
            if (blas_) {
                cublasDestroy(blas_);
            }
        }
        /*!
         * @brief 在所属设备释放资源，无参数、无额外约束。
         * @note 无返回值。
         * @code
         * { Impl state(matrix); }
         * @endcode
         */
        ~Impl() noexcept {
            int previous{};
            cudaGetDevice(&previous);
            cudaSetDevice(device_);
            release();
            cudaSetDevice(previous);
        }
        /*!
         * @brief 检查工作向量。
         * @param[in] v 向量。
         * @pre 无额外约束。
         * @note 无返回值。
         * @code
         * state.validate(v);
         * @endcode
         */
        void validate(const Vector<T>& v) const {
            detail::librarySize(v.size());
            if (v.memoryType() != MemoryType::Global || (v.size() && v.deviceId() != device_)) {
                throw std::invalid_argument("Iteration workspace requires same-device global vectors");
            }
        }
    };

    template <Scalar T, CsrIndex I>
    IterationContext<T, I>::IterationContext(const CsrMatrix<T, I>& matrix) {
        detail::librarySize(matrix.rowCount());
        detail::librarySize(matrix.columnCount());
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        impl_ = std::make_unique<Impl>(detail::freezeCanonical(matrix));
    }
    template <Scalar T, CsrIndex I>
    IterationContext<T, I>::IterationContext(detail::CanonicalCsrSnapshot<T, I> snapshot) {
        detail::librarySize(snapshot.matrix().rowCount());
        detail::librarySize(snapshot.matrix().columnCount());
        detail::OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
        impl_ = std::make_unique<Impl>(std::move(snapshot));
    }
    template <Scalar T, CsrIndex I>
    IterationContext<T, I>::~IterationContext() noexcept = default;
    template <Scalar T, CsrIndex I>
    const CsrMatrix<T, I>& IterationContext<T, I>::matrix() const noexcept {
        return impl_->matrix_;
    }
    template <Scalar T, CsrIndex I>
    operators::IterationOperations<T, I> IterationContext<T, I>::operations() const noexcept {
        return operators::IterationOperations<T, I>({impl_->spmv_.view(), impl_->blas_});
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::multiply(const Vector<T>& x, Vector<T>& y) {
        return operations().multiply(x, y);
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::clear(Vector<T>& x) {
        return operations().clear(x);
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
        return operations().residual(rhs, x, out);
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::axpy(T alpha, const Vector<T>& x, Vector<T>& y) {
        return operations().axpy(alpha, x, y);
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::scale(T alpha, Vector<T>& x) {
        return operations().scale(alpha, x);
    }
    template <Scalar T, CsrIndex I>
    T IterationContext<T, I>::dot(const Vector<T>& x, const Vector<T>& y) {
        return operations().dot(x, y);
    }
    template <Scalar T, CsrIndex I>
    T IterationContext<T, I>::norm(const Vector<T>& x) {
        return operations().norm(x);
    }
    template <Scalar T, CsrIndex I>
    void IterationContext<T, I>::jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs,
                                        const Vector<T>& product, Vector<T>& x) {
        return operations().jacobi(weight, inverse, rhs, product, x);
    }
    template class IterationContext<float, std::int32_t>;
    template class IterationContext<double, std::int32_t>;
    template class IterationContext<float, std::int64_t>;
    template class IterationContext<double, std::int64_t>;
} // namespace emberfield::linalg
