/** @file Dense.cuh @brief 借用cuBLAS句柄的稠密及向量运算。 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/Memory.cuh>
#include <cublas_v2.h>
namespace emberfield::operators::dense {
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param alpha 有限缩放系数。
     * @param count 非负向量长度。
     * @param values 可写原位向量。
     */
    template <linalg::Scalar T>
    void blasScale(cublasHandle_t handle, int count, T alpha, T* values, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param alpha 有限缩放系数。
     * @param count 非负向量长度。
     * @param x 借用只读向量。
     * @param y 借用向量；AXPY和GEMV接口为可写输出。
     */
    template <linalg::Scalar T>
    void blasAxpy(cublasHandle_t handle, int count, T alpha, const T* x, T* y, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @return 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param count 非负向量长度。
     * @param x 借用只读向量。
     * @param y 借用向量；AXPY和GEMV接口为可写输出。
     */
    template <linalg::Scalar T>
    T blasDot(cublasHandle_t handle, int count, const T* x, const T* y, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @return 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param count 非负向量长度。
     * @param oneNorm true计算一范数，否则计算二范数。
     * @param x 借用只读向量。
     */
    template <linalg::Scalar T>
    T blasNorm(cublasHandle_t handle, int count, const T* x, bool oneNorm, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param columns 非负输出列数。
     * @param input 借用行主序输入矩阵。
     * @param output 借用行主序输出区域。
     * @param rows 非负输出行数。
     */
    template <linalg::Scalar T>
    void blasTranspose(cublasHandle_t handle, int rows, int columns, const T* input, T* output, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param columns 非负输出列数。
     * @param matrix 借用行主序矩阵；对流接口为可写局部矩阵输出。
     * @param rows 非负输出行数。
     * @param x 借用只读向量。
     * @param y 借用向量；AXPY和GEMV接口为可写输出。
     */
    template <linalg::Scalar T>
    void blasGemv(cublasHandle_t handle, int rows, int columns, const T* matrix, const T* x, T* y, cudaStream_t stream);
    /** @brief 执行借用句柄上的原位数学运算。
     * @tparam T 实数精度。@param handle 借用句柄，主机标量模式。
     * @param stream 与句柄绑定一致的流，返回前同步。
     * @pre 尺寸非负，数组当前设备可访问，形状、布局及别名符合对应BLAS公式。
     * @note 标量运算返回结果，原位运算返回void；CUDA或库失败抛异常。
     * @code // Backend持有handle和数组，调用本接口执行运算。 @endcode
     * @param a 借用行主序左矩阵。
     * @param b 借用行主序右矩阵。
     * @param c 逐积分点的正体积热容，或GEMM可写行主序结果。
     * @param columns 非负输出列数。
     * @param inner 非负乘法内维度。
     * @param rows 非负输出行数。
     */
    template <linalg::Scalar T>
    void blasGemm(cublasHandle_t handle, int rows, int columns, int inner, const T* a, const T* b, T* c,
                  cudaStream_t stream);
} // namespace emberfield::operators::dense
