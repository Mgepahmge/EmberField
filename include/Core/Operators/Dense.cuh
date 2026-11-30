/**
 * @file include/Core/Operators/Dense.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装借用 cuBLAS 句柄的稠密和向量原语。
 *
 * @details 接口按实数精度派发向量缩放、点积、范数、矩阵转置和乘法，并使用传入或所属的流完成同步检查。逻辑存储布局与
 * CUDA 库约定在各操作说明。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/Memory.cuh>
#include <cublas_v2.h>
namespace emberfield::operators::dense {
    /*!
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 把 alpha 作为主机标量传给与 T 对应的 cuBLAS
     * 缩放入口。以单位步长遍历当前设备上的完整输入向量，乘积直接覆盖其元素。
     *
     * 句柄须使用主机指针模式，且由调用方保持有效。函数检查库状态并同步该句柄对应的流，供调用方随后复用数值。
     *
     * @param[in,out] values 含 count 个连续设备元素的原位输入输出。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] alpha 有限缩放系数。
     * @param[in] count 非负向量长度。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 以单位步长执行 y 加 alpha 倍的 x。两个缓冲区长度均至少为 count，x 的每个元素与 y 的同序位置对应。
     *
     * 调用者安排设备地址、句柄和流的关联。成功返回后 y
     * 中的新值可用于下一阶段；若发生库或流错误，调用者不能依赖输出完整。
     *
     * @param[in,out] y 按同序位置累加结果的连续设备向量。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] alpha 有限缩放系数。
     * @param[in] count 非负向量长度。
     * @param[in] x 借用只读向量。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 将两个设备向量的对应元素相乘并归约，标量按句柄的主机模式写入本地变量。选用与 T
     * 对应的单精度或双精度入口，两个向量步长均为一。
     *
     * 返回前同步流，所得主机标量可以直接参与 Krylov 递推系数计算。调用者保证所有元素在读取期间保持有效。
     *
     * @param[in] y 右侧连续设备向量，长度至少为 count。
     * @return 主机上的实数内积。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] count 非负向量长度。
     * @param[in] x 借用只读向量。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details oneNorm
     * 为真时调用绝对值求和入口，否则调用欧几里得范数入口。两个路径均以单位步长读取设备向量，使用主机标量模式得到结果。
     *
     * 返回前同步流。上层可据此判断残差或累加量，输入资源在整个调用中只读。
     *
     * @return 同步得到的主机一范数或二范数。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] count 非负向量长度。
     * @param[in] oneNorm true计算一范数，否则计算二范数。
     * @param[in] x 借用只读向量。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 将行主序输入视为同一存储的列主序转置，通过 GEAM 的转置操作写入独立结果缓冲区。传入的 rows 和 columns
     * 是原矩阵的维度，结果的行列数互换。
     *
     * 计算以单位输入系数和零第二项系数执行，输入输出不可重叠。返回前同步流，之后可直接消费行主序结果。
     *
     * @param[in] rows 输入矩阵的行数。
     * @param[in] columns 输入矩阵的列数。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] input 借用行主序输入矩阵。
     * @param[out] output 借用行主序输出区域。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 行主序矩阵直接借用为列主序的转置视图。cuBLAS
     * 用转置标记还原逻辑方向，将每一行与长度等于列数的设备向量相乘并求和。
     *
     * 结果长度为矩阵行数，以零旧值系数覆盖 y。调用者负责避免别名，输出在流同步成功后有效。
     *
     * @param[in] rows 输入矩阵的行数和输出向量长度。
     * @param[in] columns 输入矩阵的列数和输入向量长度。
     * @param[in] matrix 行主序只读设备矩阵。
     * @param[out] y 接收 rows 个元素的设备输出向量。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] x 借用只读向量。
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
     * @brief 执行借用句柄上的原位数学运算。
     *
     * @details 将两份行主序输入视为其列主序转置，按照右操作数、左操作数的次序提交
     * GEMM，以获得积的转置存储解释。输出缓冲区按行主序读取时即逻辑乘积。
     *
     * 左矩阵为 rows×inner，右矩阵为 inner×columns，结果为
     * rows×columns。原有输出系数为零，三个数组不能重叠，流同步后结果可用于后续原语。
     *
     * @param[out] c 容纳 rows×columns 个设备元素的行主序结果。
     *
     * @tparam T 实数精度。
     * @param[in,out] handle 借用句柄，主机标量模式。
     * @param[in] stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code
     * // Backend持有handle和数组，调用本接口执行运算。
     * @endcode
     * @param[in] a 借用行主序左矩阵。
     * @param[in] b 借用行主序右矩阵。
     * @param[in] columns 非负输出列数。
     * @param[in] inner 非负乘法内维度。
     * @param[in] rows 非负输出行数。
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
