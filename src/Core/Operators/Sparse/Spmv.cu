/**
 * @file src/Core/Operators/Sparse/Spmv.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief cuSPARSE调用与工作区查询，不拥有计划。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>
#include <Core/Operators/Utilities.cuh>
namespace emberfield::operators {
    namespace {
        template <class S>
            requires std::is_enum_v<S>
        void check(S status) {
            if (static_cast<int>(status) != 0) {
                throw std::runtime_error("SpMV failure: " + std::to_string(static_cast<int>(status)));
            }
        }
    } // namespace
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
        check(cusparseDnVecSetValues(resource.inputDescriptor_, const_cast<T*>(x.deviceData())));
        check(cusparseDnVecSetValues(resource.outputDescriptor_, y.deviceData()));
        const T one = 1, zeroValue = 0;
        check(cusparseSpMV(resource.handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, resource.matrixDescriptor_,
                           resource.inputDescriptor_, &zeroValue, resource.outputDescriptor_,
                           std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                           resource.workspace_));
        check(cudaStreamSynchronize(resource.stream_));
    }
    template <linalg::Scalar T, CsrIndex I>
    std::size_t spmvWorkspaceSize(execution::SparseView<T, I> r) {
        if (!r.matrixDescriptor_) {
            return 0;
        }
        const T one = 1, zero = 0;
        std::size_t bytes{};
        check(cusparseSpMV_bufferSize(
            r.handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, r.matrixDescriptor_, r.inputDescriptor_, &zero,
            r.outputDescriptor_, std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bytes));
        return bytes;
    }
    template void multiply<float, std::int32_t>(execution::SparseView<float, std::int32_t>, const Vector<float>&,
                                                Vector<float>&);
    template std::size_t spmvWorkspaceSize<float, std::int32_t>(execution::SparseView<float, std::int32_t>);
    template void multiply<float, std::int64_t>(execution::SparseView<float, std::int64_t>, const Vector<float>&,
                                                Vector<float>&);
    template std::size_t spmvWorkspaceSize<float, std::int64_t>(execution::SparseView<float, std::int64_t>);
    template void multiply<double, std::int32_t>(execution::SparseView<double, std::int32_t>, const Vector<double>&,
                                                 Vector<double>&);
    template std::size_t spmvWorkspaceSize<double, std::int32_t>(execution::SparseView<double, std::int32_t>);
    template void multiply<double, std::int64_t>(execution::SparseView<double, std::int64_t>, const Vector<double>&,
                                                 Vector<double>&);
    template std::size_t spmvWorkspaceSize<double, std::int64_t>(execution::SparseView<double, std::int64_t>);
} // namespace emberfield::operators
