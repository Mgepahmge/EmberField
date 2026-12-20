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
 * @brief 管理数学库资源及其执行视图。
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
     * @brief 将既有 CSR 和 SpMV 资源作为一个借用视图传递。
     *
     * @details 视图由 SpmvResources 生成，关联矩阵、句柄、矩阵描述符、
     * 可重绑的稠密输入及输出描述符、工作区和执行流。空模式用空矩阵描述符表示，
     * 乘法原语据此清零输出。有描述符时，实际向量地址由每次 multiply 调用重绑。
     * 查询暂存容量时，描述符可引用预先分配的占位向量。
     *
     * @par 生命周期与串行约定
     * 矩阵和资源持有者均须覆盖整个借用期。矩阵形状及缓冲区地址在此期间保持稳定。
     * 多个视图副本引用同一组可写描述符和工作区，调用者应顺序使用它们，
     * 并在释放或重新配置资源前完成所提交的运算。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 结构索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * const auto sparse = resources.view();
     * emberfield::operators::multiply(sparse, firstInput, firstOutput);
     * emberfield::operators::multiply(sparse, secondInput, secondOutput);
     * // 两次乘法顺序复用同一视图，输出各自保存在调用方的向量中。
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct SparseView {
    private:
        /*!
         * @brief 由资源所有者绑定已有的矩阵和执行资源。
         * @param[in] matrix 借用的设备 CSR。
         * @param[in] handle 同设备上的 cuSPARSE 句柄。
         * @param[in] descriptor 矩阵描述符，空模式时为空。
         * @param[in] input 可重绑的稠密输入描述符。
         * @param[in] output 可重绑的稠密输出描述符。
         * @param[in] workspace 已准备的设备暂存地址。
         * @param[in] device 执行设备编号。
         * @param[in] stream 句柄关联的 CUDA 流。
         */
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

        const CsrMatrix<T, I>& matrix_; //!< 借用的 CSR，形状和存储地址在使用期间保持稳定。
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
     * @brief 为迭代原语借用同一设备上的稀疏计划及 BLAS 句柄。
     *
     * @details 由 BlasHandle::borrow 从一个 SparseView 构造。IterationOperations
     * 用稀疏部分计算乘积，并用 cuBLAS 句柄计算内积、范数和向量更新。
     * 实际右端、解和工作向量由各次调用提供。
     *
     * @par 资源契约
     * 句柄使用主机指针模式，流的关联须与运行所用 SpMV 资源一致。
     * 复制视图共享原库资源，两个资源所有者及底层矩阵均覆盖其使用期。
     * 调用者负责协调共享描述符的重绑、工作区复用及原位写入。
     *
     * @tparam T 矩阵与迭代向量的实数精度。
     * @tparam I CSR 结构索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * const auto borrowed = blas.borrow(resources.view());
     * emberfield::operators::IterationOperations operations(borrowed);
     * operations.residual(rhs, x, residual);
     * const auto residualNorm = operations.norm(residual);
     * // residualNorm 可用于上层判断收敛。
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct IterationView {
    private:
        /*!
         * @brief 保存稀疏资源视图与 BLAS 句柄值。
         * @param[in] sparse 借用的稀疏执行资源。
         * @param[in] blas 与稀疏资源同设备且采用主机指针模式的 cuBLAS 句柄。
         */
        IterationView(SparseView<T, I> sparse, cublasHandle_t blas) noexcept : sparse_(sparse), blas_(blas) {}

        friend class BlasHandle;
        friend class operators::IterationOperations<T, I>;
        SparseView<T, I> sparse_; //!< 借用稀疏执行资源。
        cublasHandle_t blas_; //!< 采用主机指针模式的借用 BLAS 句柄。
    };
} // namespace emberfield::execution
