/**
 * @file include/Core/Operators/Sparse/LibraryPhases.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将 cuSPARSE 的多阶段运算分拆为可重用调用。
 *
 * @details
 * 提供工作区查询、结构计算、数值写入等底层调用包装。借入句柄、描述符及临时空间由调用方保持有效，状态按底层约定返回。
 */
/**
 * @namespace emberfield::operators::sparse
 * @brief 执行稀疏矩阵与向量运算。
 */

#pragma once
#include <concepts>
#include <cusparse.h>
#include <utility>
namespace emberfield::operators::sparse {
    /*!
     * @brief 封装cusparseSpMV_bufferSize对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMV_bufferSize), Args...>
    cusparseStatus_t spmvSize(Args&&... args) {
        return ::cusparseSpMV_bufferSize(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpMV对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMV), Args...>
    cusparseStatus_t spmv(Args&&... args) {
        return ::cusparseSpMV(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpMM_bufferSize对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMM_bufferSize), Args...>
    cusparseStatus_t spmmSize(Args&&... args) {
        return ::cusparseSpMM_bufferSize(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpMM对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMM), Args...>
    cusparseStatus_t spmm(Args&&... args) {
        return ::cusparseSpMM(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseScsrgeam2_bufferSizeExt对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseScsrgeam2_bufferSizeExt), Args...>
    cusparseStatus_t addSizeFloat(Args&&... args) {
        return ::cusparseScsrgeam2_bufferSizeExt(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseDcsrgeam2_bufferSizeExt对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseDcsrgeam2_bufferSizeExt), Args...>
    cusparseStatus_t addSizeDouble(Args&&... args) {
        return ::cusparseDcsrgeam2_bufferSizeExt(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseScsrgeam2对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseScsrgeam2), Args...>
    cusparseStatus_t addFloat(Args&&... args) {
        return ::cusparseScsrgeam2(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseDcsrgeam2对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseDcsrgeam2), Args...>
    cusparseStatus_t addDouble(Args&&... args) {
        return ::cusparseDcsrgeam2(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseXcsrgeam2Nnz对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseXcsrgeam2Nnz), Args...>
    cusparseStatus_t addNonzeros(Args&&... args) {
        return ::cusparseXcsrgeam2Nnz(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpGEMM_workEstimation对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_workEstimation), Args...>
    cusparseStatus_t productEstimate(Args&&... args) {
        return ::cusparseSpGEMM_workEstimation(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpGEMM_compute对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_compute), Args...>
    cusparseStatus_t productCompute(Args&&... args) {
        return ::cusparseSpGEMM_compute(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseSpGEMM_copy对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_copy), Args...>
    cusparseStatus_t productCopy(Args&&... args) {
        return ::cusparseSpGEMM_copy(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseCsr2cscEx2_bufferSize对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseCsr2cscEx2_bufferSize), Args...>
    cusparseStatus_t transposeSize(Args&&... args) {
        return ::cusparseCsr2cscEx2_bufferSize(std::forward<Args>(args)...);
    }
    /*!
     * @brief 封装cusparseCsr2cscEx2对应的稀疏计算阶段。
     * @tparam Args 受CUDA库精确签名约束的参数类型。
     * @param[in,out] args 借用句柄、描述符、标量、尺寸及输入输出/临时空间；查询时scratch为空。
     * @pre 遵守对应cuSPARSE阶段契约，描述符和空间由Backend保持，流由句柄绑定。
     * @return 原始cuSPARSE状态，调用者负责异常映射；不隐式分配或销毁。
     * @code
     * // Backend查询容量、分配工作区后借用资源执行本阶段。
     * @endcode
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseCsr2cscEx2), Args...>
    cusparseStatus_t transpose(Args&&... args) {
        return ::cusparseCsr2cscEx2(std::forward<Args>(args)...);
    }
} // namespace emberfield::operators::sparse
