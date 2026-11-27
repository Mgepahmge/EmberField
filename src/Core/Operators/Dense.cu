/**
 * @file src/Core/Operators/Dense.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 稠密运算精度分派及同步，不持有句柄。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::dense
 * @brief 执行稠密矩阵和向量原语。
 */

#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Dense.cuh>
#include <cusparse.h>
namespace emberfield::operators::dense {
    namespace {
        /*!
         * @brief 检查 CUDA 结果。
         * @param[in] status 状态。
         * @param[in] operation 操作。
         * @pre 名称有效。
         * @note 无返回值。
         * @code
         * check(cudaDeviceSynchronize(), "synchronize");
         * @endcode
         */
        void check(cudaError_t status, const char* operation) {
            if (status != cudaSuccess) {
                throw CudaError(status, operation);
            }
        }
        /*!
         * @brief 检查 cuBLAS 结果。
         * @param[in] status 状态。
         * @param[in] operation 操作。
         * @pre 名称有效。
         * @note 无返回值。
         * @code
         * check(cublasCreate(&handle), "cublasCreate");
         * @endcode
         */
        void check(cublasStatus_t status, const char* operation) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
            }
        }
        /*!
         * @brief 检查 cuSPARSE 结果。
         * @param[in] status 状态。
         * @param[in] operation 操作。
         * @pre 名称有效。
         * @note 无返回值。
         * @code
         * check(cusparseCreate(&handle), "cusparseCreate");
         * @endcode
         */
        void check(cusparseStatus_t status, const char* operation) {
            if (status != CUSPARSE_STATUS_SUCCESS) {
                throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
            }
        }
    } // namespace
    template <linalg::Scalar T>
    void blasScale(cublasHandle_t handle, int count, T alpha, T* values, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasScale", emberfield::NvtxColor::Cyan);
        if constexpr (std::same_as<T, float>) {
            check(cublasSscal(handle, count, &alpha, values, 1), "cublasSscal");
        }
        else {
            check(cublasDscal(handle, count, &alpha, values, 1), "cublasDscal");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }
    template void blasScale(cublasHandle_t handle, int count, float alpha, float* values, cudaStream_t stream);
    template void blasScale(cublasHandle_t handle, int count, double alpha, double* values, cudaStream_t stream);
    template <linalg::Scalar T>
    void blasAxpy(cublasHandle_t handle, int count, T alpha, const T* x, T* y, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasAxpy", emberfield::NvtxColor::Cyan);
        if constexpr (std::same_as<T, float>) {
            check(cublasSaxpy(handle, count, &alpha, x, 1, y, 1), "cublasSaxpy");
        }
        else {
            check(cublasDaxpy(handle, count, &alpha, x, 1, y, 1), "cublasDaxpy");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }
    template void blasAxpy(cublasHandle_t handle, int count, float alpha, const float* x, float* y,
                           cudaStream_t stream);
    template void blasAxpy(cublasHandle_t handle, int count, double alpha, const double* x, double* y,
                           cudaStream_t stream);
    template <linalg::Scalar T>
    T blasDot(cublasHandle_t handle, int count, const T* x, const T* y, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasDot", emberfield::NvtxColor::Cyan);
        T result{};
        if constexpr (std::same_as<T, float>) {
            check(cublasSdot(handle, count, x, 1, y, 1, &result), "cublasSdot");
        }
        else {
            check(cublasDdot(handle, count, x, 1, y, 1, &result), "cublasDdot");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
        return result;
    }
    template float blasDot(cublasHandle_t handle, int count, const float* x, const float* y, cudaStream_t stream);
    template double blasDot(cublasHandle_t handle, int count, const double* x, const double* y, cudaStream_t stream);
    template <linalg::Scalar T>
    T blasNorm(cublasHandle_t handle, int count, const T* x, bool oneNorm, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasNorm", emberfield::NvtxColor::Cyan);
        T result{};
        if constexpr (std::same_as<T, float>) {
            check(oneNorm ? cublasSasum(handle, count, x, 1, &result) : cublasSnrm2(handle, count, x, 1, &result),
                  "cuBLAS norm");
        }
        else {
            check(oneNorm ? cublasDasum(handle, count, x, 1, &result) : cublasDnrm2(handle, count, x, 1, &result),
                  "cuBLAS norm");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
        return result;
    }
    template float blasNorm(cublasHandle_t handle, int count, const float* x, bool oneNorm, cudaStream_t stream);
    template double blasNorm(cublasHandle_t handle, int count, const double* x, bool oneNorm, cudaStream_t stream);
    template <linalg::Scalar T>
    void blasTranspose(cublasHandle_t handle, int rows, int columns, const T* input, T* output, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasTranspose", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            check(cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, columns, &alpha, input, columns, &beta, input,
                              columns, output, rows),
                  "cublasSgeam");
        }
        else {
            check(cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, columns, &alpha, input, columns, &beta, input,
                              columns, output, rows),
                  "cublasDgeam");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }
    template void blasTranspose(cublasHandle_t handle, int rows, int columns, const float* input, float* output,
                                cudaStream_t stream);
    template void blasTranspose(cublasHandle_t handle, int rows, int columns, const double* input, double* output,
                                cudaStream_t stream);
    template <linalg::Scalar T>
    void blasGemv(cublasHandle_t handle, int rows, int columns, const T* matrix, const T* x, T* y,
                  cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasGemv", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            check(cublasSgemv(handle, CUBLAS_OP_T, columns, rows, &alpha, matrix, columns, x, 1, &beta, y, 1),
                  "cublasSgemv");
        }
        else {
            check(cublasDgemv(handle, CUBLAS_OP_T, columns, rows, &alpha, matrix, columns, x, 1, &beta, y, 1),
                  "cublasDgemv");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }
    template void blasGemv(cublasHandle_t handle, int rows, int columns, const float* matrix, const float* x, float* y,
                           cudaStream_t stream);
    template void blasGemv(cublasHandle_t handle, int rows, int columns, const double* matrix, const double* x,
                           double* y, cudaStream_t stream);
    template <linalg::Scalar T>
    void blasGemm(cublasHandle_t handle, int rows, int columns, int inner, const T* a, const T* b, T* c,
                  cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasGemm", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, inner, &alpha, b, columns, a, inner,
                              &beta, c, columns),
                  "cublasSgemm");
        }
        else {
            check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, inner, &alpha, b, columns, a, inner,
                              &beta, c, columns),
                  "cublasDgemm");
        }
        check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }
    template void blasGemm(cublasHandle_t handle, int rows, int columns, int inner, const float* a, const float* b,
                           float* c, cudaStream_t stream);
    template void blasGemm(cublasHandle_t handle, int rows, int columns, int inner, const double* a, const double* b,
                           double* c, cudaStream_t stream);
} // namespace emberfield::operators::dense
