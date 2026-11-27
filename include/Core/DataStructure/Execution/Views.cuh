/**
 * @file include/Core/DataStructure/Execution/Views.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief CUDA执行资源的借用值，不拥有句柄或工作区。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */

/**
 * @namespace emberfield::execution
 * @brief 提供借用式执行视图和设备作用域。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <cublas_v2.h>
#include <cusparse.h>
namespace emberfield::execution {
    /**
     * @struct emberfield::execution::SparseView
     * @brief 稀疏运算的显式资源借用，同一描述符不可并发使用。
     * @tparam T 实数。
     * @tparam I CSR索引。
     * @code
     * auto view=plan.view();
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct SparseView {
        const CsrMatrix<T, I>& matrix_; //!< 借用不可变矩阵，覆盖操作完成。
        cusparseHandle_t handle_; //!< 借用稀疏句柄。
        cusparseSpMatDescr_t matrixDescriptor_; //!< 借用固定矩阵描述符，空模式为空。
        cusparseDnVecDescr_t inputDescriptor_, //!< 借用的输入向量描述符，可重新绑定。
            outputDescriptor_; //!< 借用的输出向量描述符，可重新绑定。
        void* workspace_; //!< 借用足量设备临时空间。
        int device_; //!< 所属设备。
        cudaStream_t stream_{}; //!< 执行流，调用方保证句柄绑定相同流。
    };
    /**
     * @struct emberfield::execution::IterationView
     * @brief 迭代原语借用的执行资源集合。
     * @tparam T 实数。
     * @tparam I 索引。
     * @code
     * auto view=context.operations();
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct IterationView {
        SparseView<T, I> sparse_; //!< 借用稀疏执行资源。
        cublasHandle_t blas_; //!< 借用BLAS句柄，host标量模式。
    };
} // namespace emberfield::execution
