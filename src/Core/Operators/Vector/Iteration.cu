/**
 * @file src/Core/Operators/Vector/Iteration.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用BLAS/SpMV资源的向量、归约及Jacobi原语。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators
 * @brief 封装 CUDA 数学库调用及自写设备函数的启动。
 */

#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Kernel/Vector/Jacobi.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>
#include <Core/Operators/Utilities.cuh>
#include <Core/Operators/Vector/Iteration.cuh>
namespace emberfield::operators {
    using linalg::Scalar;

    namespace {
        template <class S>
            requires std::is_enum_v<S>
        void check(S status) {
            if (static_cast<int>(status) != 0) {
                throw std::runtime_error("CUDA iteration library failure: " + std::to_string(static_cast<int>(status)));
            }
        }
    } // namespace
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::multiply(const Vector<T>& x, Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::multiply",
                                    emberfield::NvtxColor::Cyan);
        operators::multiply(execution_.sparse_, x, y);
    }
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::clear(Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::clear",
                                    emberfield::NvtxColor::Cyan);
        validate(x);
        detail::OperationScope scope(execution_.sparse_.device_);
        detail::zero(x.deviceData(), x.size());
    }
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::residual",
                                    emberfield::NvtxColor::Cyan);
        validate(rhs);
        if (rhs.size() != out.size() || (rhs.size() && rhs.data() == out.data())) {
            throw std::invalid_argument("Residual shape or alias mismatch");
        }
        multiply(x, out);
        scale(T(-1), out);
        axpy(T(1), rhs, out);
    }
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::axpy(T alpha, const Vector<T>& x, Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::axpy", emberfield::NvtxColor::Cyan);
        validate(x);
        validate(y);
        if (x.size() != y.size()) {
            throw std::invalid_argument("AXPY shape mismatch");
        }
        if (x.empty()) {
            return;
        }
        detail::OperationScope scope(execution_.sparse_.device_);
        if constexpr (std::same_as<T, float>) {
            check(cublasSaxpy(execution_.blas_, detail::librarySize(x.size()), &alpha, x.deviceData(), 1,
                              y.deviceData(), 1));
        }
        else {
            check(cublasDaxpy(execution_.blas_, detail::librarySize(x.size()), &alpha, x.deviceData(), 1,
                              y.deviceData(), 1));
        }
        check(cudaStreamSynchronize(execution_.sparse_.stream_));
    }
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::scale(T alpha, Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::scale",
                                    emberfield::NvtxColor::Cyan);
        validate(x);
        if (x.empty()) {
            return;
        }
        detail::OperationScope scope(execution_.sparse_.device_);
        if constexpr (std::same_as<T, float>) {
            check(cublasSscal(execution_.blas_, detail::librarySize(x.size()), &alpha, x.deviceData(), 1));
        }
        else {
            check(cublasDscal(execution_.blas_, detail::librarySize(x.size()), &alpha, x.deviceData(), 1));
        }
        check(cudaStreamSynchronize(execution_.sparse_.stream_));
    }
    template <Scalar T, CsrIndex I>
    T IterationOperations<T, I>::dot(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::dot", emberfield::NvtxColor::Cyan);
        validate(x);
        validate(y);
        if (x.size() != y.size()) {
            throw std::invalid_argument("Dot shape mismatch");
        }
        T result{};
        if (x.empty()) {
            return result;
        }
        detail::OperationScope scope(execution_.sparse_.device_);
        if constexpr (std::same_as<T, float>) {
            check(cublasSdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, y.deviceData(), 1,
                             &result));
        }
        else {
            check(cublasDdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, y.deviceData(), 1,
                             &result));
        }
        return result;
    }
    template <Scalar T, CsrIndex I>
    T IterationOperations<T, I>::norm(const Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::norm", emberfield::NvtxColor::Cyan);
        validate(x);
        T result{};
        if (x.empty()) {
            return result;
        }
        detail::OperationScope scope(execution_.sparse_.device_);
        if constexpr (std::same_as<T, float>) {
            check(cublasSnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result));
        }
        else {
            check(cublasDnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result));
        }
        return result;
    }
    template <Scalar T, CsrIndex I>
    void IterationOperations<T, I>::jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs,
                                           const Vector<T>& product, Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::jacobi",
                                    emberfield::NvtxColor::Cyan);
        validate(inverse);
        validate(rhs);
        validate(product);
        validate(x);
        if (inverse.size() != x.size() || rhs.size() != x.size() || product.size() != x.size()) {
            throw std::invalid_argument("Jacobi shape mismatch");
        }
        if (x.empty()) {
            return;
        }
        detail::OperationScope scope(execution_.sparse_.device_);
        const int n = detail::librarySize(x.size());
        kernels::vector::update<<<(static_cast<unsigned>(n) + 255) / 256, 256, 0, execution_.sparse_.stream_>>>(
            n, weight, inverse.deviceData(), rhs.deviceData(), product.deviceData(), x.deviceData());
        check(cudaGetLastError());
        check(cudaStreamSynchronize(execution_.sparse_.stream_));
    }
    template class IterationOperations<float, std::int32_t>;
    template class IterationOperations<float, std::int64_t>;
    template class IterationOperations<double, std::int32_t>;
    template class IterationOperations<double, std::int64_t>;
} // namespace emberfield::operators
