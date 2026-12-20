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
        /*!
         * @brief 检查 CUDA 或 cuSPARSE 在 SpMV 路径返回的状态。
         * @tparam S CUDA 运行时或 cuSPARSE 状态类型。
         * @param[in] status 待检查的状态，零表示成功。
         * @throws std::runtime_error 状态非零，异常含状态整数。
         */
        template <class S>
            requires std::same_as<S, cudaError_t> || std::same_as<S, cusparseStatus_t>
        void checkSpmv(S status) {
            if (static_cast<int>(status) != 0) {
                throw std::runtime_error("SpMV failure: " + std::to_string(static_cast<int>(status)));
            }
        }
    } // namespace detail

    /*!
     * @brief 使用已准备的稀疏资源同步覆盖 y=A*x。
     *
     * @details 每次调用借用同一 CSR、描述符及工作区，只为实际输入、输出重新绑定向量地址。
     *
     * @par 设备校验与计算
     * 1. 核对 x 长度为矩阵列数、y 长度为行数。要求 Global 存储、
     *    非空向量属于资源设备且输入输出不交叠。
     * 2. 进入资源所属设备。若矩阵描述符为空，在默认流清零 y 并等待完成。
     * 3. 否则将两个向量描述符绑定到本次设备地址，以非转置方向和默认算法提交
     *    cuSPARSE SpMV。alpha=1、beta=0，旧输出无需初始化。
     * 4. 等待资源流完成后返回，保留 y 的分配。调用失败时描述符可能已经重绑，
     *    输出可能已有部分写入。
     *
     * @par 复用条件
     * 稀疏描述符持续引用同一份 CSR 数据，输入和输出描述符逐次重绑，
     * 工作区按相同矩阵和默认算法查询得到。矩阵形状、底层数组地址或执行配置变化时，
     * 资源持有方须重新确认原描述符与暂存仍适用。空模式沿用输出向量的现有存储。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 行偏移与列索引类型。
     * @param[in] resource 已准备的矩阵、执行流、描述符及工作区视图。
     * @param[in] x 矩阵列空间中的设备输入。
     * @param[out] y 矩阵行空间中的独立设备输出。
     * @pre 借用资源覆盖本次调用，生产端已完成或已建立执行依赖。
     * 句柄使用主机指针模式并与执行流绑定一致，同一组可写描述符串行使用。
     * @throws std::invalid_argument 形状、设备、存储策略或别名校验失败。
     * @throws std::runtime_error 描述符重绑、计算或同步失败。
     * @throws CudaError 设备作用域切换或空模式清零失败。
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
        linalg::detail::OperationScope scope(resource.device_);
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
     * @brief 查询描述符组合所需的默认 SpMV 暂存容量。
     *
     * @details 空矩阵描述符直接返回零。其余情况以绑定有效地址的向量描述符，
     * 按非转置、alpha=1、beta=0 及模板精度查询默认算法。
     * 这些配置与实际乘法一致，工作区由资源持有方根据结果分配。
     *
     * @tparam T 与描述符一致的实数精度。
     * @tparam I CSR 结构索引类型。
     * @param[in] r 同设备的准备视图，向量可绑定合法占位地址。
     * @pre 当前设备与视图一致，句柄采用主机指针模式。
     * @return 本次配置所需的设备暂存字节数。
     * @throws std::runtime_error cuSPARSE 查询失败。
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
