/**
 * @file src/Backend/Solver/LinearAlgebra/SpmvPlan.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现共享只读快照与可复用cuSPARSE资源。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */

/**
 * @namespace emberfield::linalg::detail
 * @brief 提供设备校验、规范 CSR 快照和数学库调用的内部实现。
 */

#include <Backend/Solver/LinearAlgebra/SpmvPlan.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>
#include <cusparse.h>
/**
 * @brief 线性代数内部稀疏执行资源实现。 */
namespace emberfield::linalg::detail {
    namespace {
        /*!
         * @brief 检查库状态。
         * @param[in] status 库返回值。
         * @pre 无。
         * @return 无，失败runtime_error。
         * @code
         * check(CUSPARSE_STATUS_SUCCESS);
         * @endcode
         */
        void check(cusparseStatus_t status) {
            if (status != CUSPARSE_STATUS_SUCCESS) {
                throw std::runtime_error("cuSPARSE SpMV failure: " + std::to_string(static_cast<int>(status)));
            }
        }
        /*!
         * @brief 检查CUDA状态。
         * @param[in] status 返回值。
         * @pre 无。
         * @return 无，失败CudaError。
         * @code
         * check(cudaGetLastError());
         * @endcode
         */
        void check(cudaError_t status) {
            if (status != cudaSuccess) {
                throw CudaError(status, "SpMV");
            }
        }
    } // namespace
    /**
     * @brief 描述符先释放，随后释放其数组。
     * @tparam T 精度。
     * @tparam I 索引。
     * @code
     * Impl state(frozen);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    struct SpmvPlan<T, I>::Impl {
        CanonicalCsrSnapshot<T, I> snapshot_; //!< 矩阵强所有权。
        Vector<T> input_, //!< 用于初始化稠密描述符的输入向量。
            output_; //!< 用于初始化稠密描述符的输出向量。
        CudaBuffer<std::byte> workspace_; //!< 固定操作工作区。
        cusparseHandle_t sparse_{}; //!< 稀疏句柄。
        cusparseSpMatDescr_t a_{}; //!< 固定矩阵描述符。
        cusparseDnVecDescr_t x_{}, //!< 可重绑的稠密输入描述符。
            y_{}; //!< 可重绑的稠密输出描述符。
        int device_{}; //!< 所属设备。
        /*!
         * @brief 构建资源。
         * @param[in] snapshot 不可变来源。
         * @pre 已切换所属设备。
         * @note 无。
         * @code
         * Impl state(frozen);
         * @endcode
         */
        explicit Impl(CanonicalCsrSnapshot<T, I> snapshot) :
            snapshot_(std::move(snapshot)), input_(snapshot_.matrix().columnCount()),
            output_(snapshot_.matrix().rowCount()) {
            const auto& matrix_ = snapshot_.matrix();
            check(cudaGetDevice(&device_));
            try {
                check(cusparseCreate(&sparse_));
                if (matrix_.rowCount() && matrix_.columnCount() && matrix_.nonZeroCount()) {
                    const auto index = sizeof(I) == 4 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
                    const auto type = std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F;
                    check(cusparseCreateCsr(&a_, matrix_.rowCount(), matrix_.columnCount(), matrix_.nonZeroCount(),
                                            const_cast<I*>(matrix_.rowOffsets().deviceData()),
                                            const_cast<I*>(matrix_.columnIndices().deviceData()),
                                            const_cast<T*>(matrix_.values().deviceData()), index, index,
                                            CUSPARSE_INDEX_BASE_ZERO, type));
                    check(cusparseCreateDnVec(&x_, input_.size(), input_.deviceData(), type));
                    check(cusparseCreateDnVec(&y_, output_.size(), output_.deviceData(), type));
                    const auto size = operators::spmvWorkspaceSize(
                        execution::SparseView<T, I>{matrix_, sparse_, a_, x_, y_, nullptr, device_, nullptr});
                    workspace_ = CudaBuffer<std::byte>(size);
                }
            }
            catch (...) {
                release();
                throw;
            }
        }
        /*!
         * @brief 释放库资源，无参数；当前设备为所属设备。
         * @note 无，不抛异常。
         * @code
         * state.release();
         * @endcode
         */
        void release() noexcept {
            if (y_) {
                cusparseDestroyDnVec(y_);
            }
            if (x_) {
                cusparseDestroyDnVec(x_);
            }
            if (a_) {
                cusparseDestroySpMat(a_);
            }
            if (sparse_) {
                cusparseDestroy(sparse_);
            }
        }
        /*!
         * @brief RAII释放，无参数无前提。
         * @note 无。
         * @code
         * { Impl s(frozen); }
         * @endcode
         */
        ~Impl() noexcept {
            int previous{};
            cudaGetDevice(&previous);
            cudaSetDevice(device_);
            release();
            cudaSetDevice(previous);
        }
    };
    template <Scalar T, CsrIndex I>
    SpmvPlan<T, I>::SpmvPlan(CanonicalCsrSnapshot<T, I> snapshot) {
        librarySize(snapshot.matrix().rowCount());
        librarySize(snapshot.matrix().columnCount());
        OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
        impl_ = std::make_unique<Impl>(std::move(snapshot));
    }
    template <Scalar T, CsrIndex I>
    SpmvPlan<T, I>::~SpmvPlan() noexcept = default;
    template <Scalar T, CsrIndex I>
    const CsrMatrix<T, I>& SpmvPlan<T, I>::matrix() const noexcept {
        return impl_->snapshot_.matrix();
    }
    template <Scalar T, CsrIndex I>
    execution::SparseView<T, I> SpmvPlan<T, I>::view() const noexcept {
        return {matrix(),       impl_->sparse_, impl_->a_, impl_->x_, impl_->y_, impl_->workspace_.deviceData(),
                impl_->device_, nullptr};
    }
    template <Scalar T, CsrIndex I>
    void SpmvPlan<T, I>::multiply(const Vector<T>& x, Vector<T>& y) {
        operators::multiply(view(), x, y);
    }

    template class SpmvPlan<float, std::int32_t>;
    template class SpmvPlan<double, std::int32_t>;
    template class SpmvPlan<float, std::int64_t>;
    template class SpmvPlan<double, std::int64_t>;
} // namespace emberfield::linalg::detail
