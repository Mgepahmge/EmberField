/**
 * @file include/Core/DataStructure/Execution/Views.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供库执行资源的非拥有借用视图。
 *
 * @details 视图链接不可变 CSR、可重绑描述符和临时空间，迭代视图另带 BLAS 资源。仅资源构造者和 Core
 * 运算能访问底层句柄，引用及借用有效期由所有者控制。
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
    class BlasHandle;
    template <linalg::Scalar T, CsrIndex I>
    struct SparseView;
} // namespace emberfield::execution
namespace emberfield::operators {
    template <linalg::Scalar T, CsrIndex I>
    class SpmvResources;
    template <linalg::Scalar T, CsrIndex I>
    class IterationOperations;
    template <linalg::Scalar T, CsrIndex I>
    void multiply(execution::SparseView<T, I> resource, const Vector<T>& x, Vector<T>& y);
    template <linalg::Scalar T, CsrIndex I>
    std::size_t spmvWorkspaceSize(execution::SparseView<T, I> resource);
} // namespace emberfield::operators
namespace emberfield::execution {
    /**
     * @struct emberfield::execution::SparseView
     * @brief 借用已经准备好的稀疏矩阵执行资源。
     *
     * @details
     * 视图链接同设备规范矩阵、库句柄和可重绑的输入输出描述符，另含工作区地址与执行流。视图的指针和引用仍由
     * SpmvResources 及矩阵持有者控制， 只有 Core 运算访问其底层表示。
     *
     * 复制视图与原视图共享可写执行资源，因此不可将副本当成独立并发计划。只有执行资源与矩阵都存活时才能发起同步乘法。
     *
     * @tparam T 实数。
     * @tparam I CSR索引。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto resource = resources.view();
     * multiply(resource, x, y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct SparseView {
    private:
        SparseView(const CsrMatrix<T, I>& matrix, cusparseHandle_t handle, cusparseSpMatDescr_t descriptor,
                   cusparseDnVecDescr_t input, cusparseDnVecDescr_t output, void* workspace, int device,
                   cudaStream_t stream) noexcept :
            matrix_(matrix), handle_(handle), matrixDescriptor_(descriptor), inputDescriptor_(input),
            outputDescriptor_(output), workspace_(workspace), device_(device), stream_(stream) {}

        friend class operators::SpmvResources<T, I>;
        friend class operators::IterationOperations<T, I>;
        template <linalg::Scalar U, CsrIndex J>
        friend void operators::multiply(SparseView<U, J>, const Vector<U>&, Vector<U>&);
        template <linalg::Scalar U, CsrIndex J>
        friend std::size_t operators::spmvWorkspaceSize(SparseView<U, J>);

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
     * @brief 借用同一矩阵计划及 BLAS 上下文组成迭代资源。
     *
     * @details
     * 视图把 SpMV 资源与支持 host 标量的 BLAS 句柄组合在一起，供 IterationOperations
     * 将矩阵乘和向量原语用于同一设备上的递推。输入、输出和算法工作向量在调用原语时分别给出。
     *
     * 拷贝视图不会克隆句柄或工作区。两个所有者须覆盖整个运算，任何共享描述符的重绑及原位操作要由调用者串行执行。
     *
     * @tparam T 实数。
     * @tparam I 索引。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto borrowed = blas.borrow(resources.view());
     * emberfield::operators::IterationOperations<double> operations(borrowed);
     * operations.multiply(x, y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct IterationView {
    private:
        IterationView(SparseView<T, I> sparse, cublasHandle_t blas) noexcept : sparse_(sparse), blas_(blas) {}

        friend class BlasHandle;
        friend class operators::IterationOperations<T, I>;
        SparseView<T, I> sparse_; //!< 借用稀疏执行资源。
        cublasHandle_t blas_; //!< 借用BLAS句柄，host标量模式。
    };
} // namespace emberfield::execution
