/**
 * @file include/Core/Operators/Sparse/Spmv.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在已准备的稀疏资源上执行同步 SpMV。
 *
 * @details
 * 查询操作用绑定的矩阵和占位描述符估算临时空间。执行操作检查向量设备与尺寸并重绑描述符，使用既有缓冲区完成乘法；空模式按零矩阵处理。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Execution/Views.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Utilities.cuh>
namespace emberfield::operators {
    namespace detail {
        template <class S>
            requires std::same_as<S, cudaError_t> || std::same_as<S, cusparseStatus_t>
        void checkSpmv(S status) {
            if (static_cast<int>(status) != 0) {
                throw std::runtime_error("SpMV failure: " + std::to_string(static_cast<int>(status)));
            }
        }
    } // namespace detail

    /*!
     * @brief 同步写y=A*x，不分配描述符或临时空间。
     * @tparam T 实数。
     * @tparam I 索引。
     * @param[in] resource 已准备资源。
     * @param[in] x 只读输入。
     * @param[out] y 在乘法成功后保存结果的设备向量。
     * @pre x长为矩阵列数，y长为行数，同设备global且无重叠。
     * @note 无；库异常传播，失败后不得使用本次输出。
     * @code
     * multiply(plan.view(),x,y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    void multiply(execution::SparseView<T, I> resource, const Vector<T>& x, Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE("emberfield::linalg::detail::SpmvPlan::multiply");
        const auto& a = resource.matrix_;
        if (x.size() != a.columnCount() || y.size() != a.rowCount() || x.memoryType() != MemoryType::Global ||
            y.memoryType() != MemoryType::Global || (x.size() && x.deviceId() != resource.device_) ||
            (y.size() && y.deviceId() != resource.device_) || (x.size() && x.data() == y.data())) {
            throw std::invalid_argument("SpMV shape, device, storage or alias mismatch");
        }
        detail::OperationScope scope(resource.device_);
        if (!resource.matrixDescriptor_) {
            detail::zero(y.deviceData(), y.size());
            return;
        }
        detail::checkSpmv(cusparseDnVecSetValues(resource.inputDescriptor_, const_cast<T*>(x.deviceData())));
        detail::checkSpmv(cusparseDnVecSetValues(resource.outputDescriptor_, y.deviceData()));
        const T one = 1, zeroValue = 0;
        detail::checkSpmv(cusparseSpMV(resource.handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                       resource.matrixDescriptor_, resource.inputDescriptor_, &zeroValue,
                                       resource.outputDescriptor_, std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F,
                                       CUSPARSE_SPMV_ALG_DEFAULT, resource.workspace_));
        detail::checkSpmv(cudaStreamSynchronize(resource.stream_));
    }
    /*!
     * @brief 查询绑定矩阵和向量描述符所需的临时字节数。
     *
     * @details
     * 对空模式返回零。其余情况用规范
     * CSR、已绑定的输入输出占位数据、固定乘法系数以及后续乘法采用的默认算法查询缓冲区容量。
     *
     * 视图保留借用关系。调用方根据查询结果分配设备工作区，执行乘法期间保持工作区和描述符有效。
     *
     * @tparam T 实数。
     * @tparam I 索引。
     * @param[in] r 已绑定矩阵和合法占位数据的只读视图。
     * @pre 调用线程当前设备与视图创建时一致。
     * @return SpMV 所需的工作区字节数。
     * @throws std::runtime_error cuSPARSE 工作区查询失败。
     *
     * @code{.cpp}
     * auto bytes = spmvWorkspaceSize(resource);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    std::size_t spmvWorkspaceSize(execution::SparseView<T, I> r) {
        if (!r.matrixDescriptor_) {
            return 0;
        }
        const T one = 1, zero = 0;
        std::size_t bytes{};
        detail::checkSpmv(cusparseSpMV_bufferSize(
            r.handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, r.matrixDescriptor_, r.inputDescriptor_, &zero,
            r.outputDescriptor_, std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bytes));
        return bytes;
    }


} // namespace emberfield::operators
