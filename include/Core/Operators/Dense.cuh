/**
 * @file include/Core/Operators/Dense.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装借用 cuBLAS 句柄的稠密和向量原语。
 *
 * @details 接口按实数精度派发向量缩放、点积、范数、矩阵转置和乘法，并使用传入或所属的流完成同步检查。逻辑存储布局与
 * CUDA 库约定在各操作说明。
 * 调用者保持设备数组和句柄有效，句柄使用主机指针模式并与传入流绑定一致。
 * 每次库调用成功后同步该流，失败时可写缓冲区可能已被修改。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/Memory.cuh>
#include <cublas_v2.h>

/**
 * @namespace emberfield::operators::dense
 * @brief 提供在借用的 cuBLAS 句柄上执行的稠密和向量原语。
 * @details 封装精度派发、行主序矩阵的库视图及调用完成后的流同步。
 */
namespace emberfield::operators::dense {
    /*!
     * @brief 原位缩放连续设备向量。
     *
     * @details 以单位步长执行 values[i]←alpha*values[i]。按 T 选择单精度或双精度的 SCAL。alpha
     * 通过主机地址传给库，结果直接覆盖输入，调用方可在流同步成功后复用向量。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] count 连续向量的元素数。
     * @param[in] alpha 缩放系数，通过主机指针传入。
     * @param[in,out] values 长度至少为 count 的设备向量。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，count 非负，数组容量满足元素数，写入区遵循该库运算的别名约定。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    void blasScale(cublasHandle_t handle, int count, T alpha, T* values, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasScale", emberfield::NvtxColor::Cyan);
        if constexpr (std::same_as<T, float>) {
            execution::check(cublasSscal(handle, count, &alpha, values, 1), "cublasSscal");
        }
        else {
            execution::check(cublasDscal(handle, count, &alpha, values, 1), "cublasDscal");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }

    /*!
     * @brief 将缩放后的输入向量累加到目标。
     *
     * @details 按 T 选择 SAXPY 或 DAXPY，以单位步长执行 y[i]←y[i]+alpha*x[i]。y 的旧值参与计算，x
     * 在调用期间只读。两个向量的分量一一对应。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] count 两个向量参与计算的元素数。
     * @param[in] alpha 主机缩放系数。
     * @param[in] x 连续设备输入。
     * @param[in,out] y 连续设备累加目标。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，count 非负，数组容量满足元素数，写入区遵循该库运算的别名约定。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    void blasAxpy(cublasHandle_t handle, int count, T alpha, const T* x, T* y, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasAxpy", emberfield::NvtxColor::Cyan);
        if constexpr (std::same_as<T, float>) {
            execution::check(cublasSaxpy(handle, count, &alpha, x, 1, y, 1), "cublasSaxpy");
        }
        else {
            execution::check(cublasDaxpy(handle, count, &alpha, x, 1, y, 1), "cublasDaxpy");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }

    /*!
     * @brief 计算两个连续设备向量的实数内积。
     *
     * @details 计算 Σ_i x[i]*y[i]，单精度与双精度分别传给对应的 DOT
     * 入口。结果通过主机指针模式写入局部标量，流同步后返回，可直接用于 Krylov 递推。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] count 两个向量参与内积的元素数。
     * @param[in] x 左设备向量。
     * @param[in] y 右设备向量，可与 x 指向同一输入。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，count 非负，数组容量满足元素数，写入区遵循该库运算的别名约定。
     * @return 主机上的内积，精度为 T。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    T blasDot(cublasHandle_t handle, int count, const T* x, const T* y, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasDot", emberfield::NvtxColor::Cyan);
        T result{};
        if constexpr (std::same_as<T, float>) {
            execution::check(cublasSdot(handle, count, x, 1, y, 1, &result), "cublasSdot");
        }
        else {
            execution::check(cublasDdot(handle, count, x, 1, y, 1, &result), "cublasDdot");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
        return result;
    }

    /*!
     * @brief 计算连续设备向量的一范数或二范数。
     *
     * @details oneNorm 为真时调用 ASUM，计算绝对值之和。否则使用 NRM2
     * 计算欧几里得范数。两条路径均采用单位步长，把标量结果写到主机，再同步句柄关联的流。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] count 参与规约的元素数。
     * @param[in] x 连续设备向量。
     * @param[in] oneNorm 为真时选择一范数，否则选择二范数。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，count 非负，数组容量满足元素数，写入区遵循该库运算的别名约定。
     * @return 主机上的范数，精度为 T。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    T blasNorm(cublasHandle_t handle, int count, const T* x, bool oneNorm, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasNorm", emberfield::NvtxColor::Cyan);
        T result{};
        if constexpr (std::same_as<T, float>) {
            execution::check(oneNorm ? cublasSasum(handle, count, x, 1, &result)
                                     : cublasSnrm2(handle, count, x, 1, &result),
                             "cuBLAS norm");
        }
        else {
            execution::check(oneNorm ? cublasDasum(handle, count, x, 1, &result)
                                     : cublasDnrm2(handle, count, x, 1, &result),
                             "cuBLAS norm");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
        return result;
    }

    /*!
     * @brief 将行主序设备矩阵转置至独立矩阵。
     *
     * @details 直接借用行主序存储执行 cuBLAS 运算。
     *
     * @par 布局转换
     * 行主序 rows×columns 输入的线性存储与列主序 columns×rows 转置视图相同。将此视图以列主维距 columns 传给 GEAM
     * 并指定转置，得到列主序 rows×columns 输出，列主维距为 rows。将该输出解释为行主序时，形状为 columns×rows，坐标满足
     * output[j*rows+i]=input[i*columns+j]。
     *
     * @par 写回约定
     * GEAM 取 alpha=1、beta=0，复用输入地址作为第二个描述参数，独立写出全部转置结果。无需创建布局转换缓冲。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] rows 原矩阵的行数。
     * @param[in] columns 原矩阵的列数。
     * @param[in] input 行主序设备输入。
     * @param[out] output 容纳 rows*columns 项的独立设备缓冲。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，形状及维距符合对应 cuBLAS 入口要求，输出与输入不重叠。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    void blasTranspose(cublasHandle_t handle, int rows, int columns, const T* input, T* output, cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasTranspose", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            execution::check(cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, columns, &alpha, input, columns, &beta,
                                         input, columns, output, rows),
                             "cublasSgeam");
        }
        else {
            execution::check(cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, columns, &alpha, input, columns, &beta,
                                         input, columns, output, rows),
                             "cublasDgeam");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }

    /*!
     * @brief 计算行主序稠密矩阵与向量的乘积。
     *
     * @details 直接借用行主序存储执行 cuBLAS 运算。
     *
     * @par 库视图
     * 输入 A 的逻辑形状为 rows×columns。将其线性存储视为列主序 Aᵀ，维度为 columns×rows，列主维距为 columns。GEMV
     * 使用转置操作恢复 A，所以 x 的长度为 columns，结果长度为 rows。
     *
     * @par 数值写回
     * 设 alpha=1、beta=0，两个向量均使用单位步长。目标收到 y=A*x，无需预填初值。输出与输入使用独立存储。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] rows 原矩阵行数，亦为结果长度。
     * @param[in] columns 原矩阵列数，亦为输入向量长度。
     * @param[in] matrix 紧凑行主序设备矩阵。
     * @param[in] x 长度至少为 columns 的设备输入。
     * @param[out] y 长度至少为 rows 的设备输出。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，形状及维距符合对应 cuBLAS 入口要求，输出与输入不重叠。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     */
    template <linalg::Scalar T>
    void blasGemv(cublasHandle_t handle, int rows, int columns, const T* matrix, const T* x, T* y,
                  cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasGemv", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            execution::check(
                cublasSgemv(handle, CUBLAS_OP_T, columns, rows, &alpha, matrix, columns, x, 1, &beta, y, 1),
                "cublasSgemv");
        }
        else {
            execution::check(
                cublasDgemv(handle, CUBLAS_OP_T, columns, rows, &alpha, matrix, columns, x, 1, &beta, y, 1),
                "cublasDgemv");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }

    /*!
     * @brief 计算两个行主序稠密设备矩阵的乘积。
     *
     * @details 直接借用行主序存储执行 cuBLAS 运算。
     *
     * @par 从行主序到库调用
     * A 为 rows×inner，B 为 inner×columns。其线性存储分别对应列主序 Aᵀ、Bᵀ。利用 (AB)ᵀ=BᵀAᵀ，以 B 在前、A
     * 在后的顺序提交列主序 GEMM，两份操作数均使用非转置标记。
     *
     * @par 形状与数值
     * 传给库的三个维度为 columns、rows、inner，Bᵀ、Aᵀ 和输出的列主维距分别为
     * columns、inner、columns。alpha=1、beta=0，因此输出覆盖全部逻辑乘积。将列主序 columns×rows 结果解释为行主序时得到
     * rows×columns。对于 2×3 乘 3×4，库实际处理 4×3 乘 3×2 的视图，输出仍按 2×4 行主序读取。
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @param[in] handle 借用的 cuBLAS 句柄。
     * @param[in] rows 左矩阵和结果的行数。
     * @param[in] columns 右矩阵和结果的列数。
     * @param[in] inner 左矩阵列数及右矩阵行数。
     * @param[in] a 紧凑行主序左矩阵。
     * @param[in] b 紧凑行主序右矩阵。
     * @param[out] c 容纳 rows*columns 项的行主序设备结果。
     * @param[in] stream 与句柄绑定相同的流，正常返回前已完成同步。
     * @pre 当前设备可访问所有缓冲区，形状及维距符合对应 cuBLAS 入口要求，输出与输入不重叠。
     * @throws std::runtime_error cuBLAS 调用失败。
     * @throws CudaError 流同步失败。
     *
     * @code{.cpp}
     * // a、b、c 分别指向 2×3、3×4、2×4 的紧凑设备矩阵。
     * emberfield::execution::BlasHandle blas;
     * blasGemm(blas.get(), 2, 4, 3, a, b, c, nullptr);
     * // 返回后可按 2×4 行主序读取 c。
     * @endcode
     */
    template <linalg::Scalar T>
    void blasGemm(cublasHandle_t handle, int rows, int columns, int inner, const T* a, const T* b, T* c,
                  cudaStream_t stream) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::blasGemm", emberfield::NvtxColor::Cyan);
        const T alpha{1}, beta{};
        if constexpr (std::same_as<T, float>) {
            execution::check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, inner, &alpha, b, columns, a,
                                         inner, &beta, c, columns),
                             "cublasSgemm");
        }
        else {
            execution::check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, inner, &alpha, b, columns, a,
                                         inner, &beta, c, columns),
                             "cublasDgemm");
        }
        execution::check(cudaStreamSynchronize(stream), "cuBLAS synchronize");
    }


} // namespace emberfield::operators::dense
