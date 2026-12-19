/**
 * @file include/Core/Operators/Sparse/SpmvResources.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 绑定规范 CSR、占位数据和可重用乘法描述符。
 *
 * @details 状态借用矩阵本体，拥有与矩阵同设备的句柄、描述符、初始向量和 SpMV
 * 工作区。视图可借给运算并由状态持有者负责串行与生命周期。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>

namespace emberfield::operators {
    /**
     * @class emberfield::operators::SpmvResources
     * @brief 持有对固定设备 CSR 重复执行 SpMV 所需的库资源。
     *
     * @details 构造建立可反复绑定向量地址的描述符和一次分配的工作区，矩阵由调用方持有。
     *
     * @par 准备及空模式
     * 占位输入按矩阵列数分配，输出按行数分配。两者为库工作区查询提供有效地址。
     * 行数、列数及存储条目数均为正时，资源绑定原 CSR 矩阵描述符及两份向量描述符，
     * 查询并分配默认 SpMV 算法的暂存。任一规模为零时矩阵描述符保持为空，
     * 乘法原语随后采用清零路径。
     *
     * @par 与上级资源预算配合
     * 构造方可传入一份候选余额，为多个描述符组合累计计量库查询得到的显式工作区。
     * 每份资源只在其工作区分配成功后扣除相应字节。占位向量和库对象的开销
     * 由上级按各自的计量规则处理。两份资源可复用同一个主机余额变量，
     * 但各自持有独立的 cuSPARSE 句柄、描述符和工作区。
     *
     * @par 生存期及串行调用
     * view 借出矩阵、句柄、描述符、工作区、设备编号及默认流。每个乘法调用重绑同一对
     * 向量描述符。视图副本共享其可写状态，调用者须串行使用，确保矩阵地址和存储在
     * 使用期间固定。部分构造失败时，已获得资源由各 RAII 成员释放。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 结构索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // matrix 在当前设备上，两个输入和两个输出分别按列数和行数分配。
     * emberfield::operators::SpmvResources resources(matrix);
     * const auto view = resources.view();
     * emberfield::operators::multiply(view, x, y);
     * emberfield::operators::multiply(view, nextX, nextY);
     * // 两次调用共用描述符和暂存，各自返回时结果已可用。
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    class SpmvResources {
    public:
        /*!
         * @brief 为指定设备上的规范 CSR 创建可复用乘法资源。
         *
         * @details 创建占位向量及 cuSPARSE 句柄，记录当前设备。
         * 非空模式依次建立矩阵描述符、输入描述符和输出描述符，再借出视图查询工作区并分配。
         * 空模式仍保留矩阵借用、占位向量及句柄。RAII 成员负责失败时的资源释放。
         * 传入有效余额时，查询取得的工作区容量超过余额即停止构造。分配成功后扣减余额，
         * 空模式和空预算指针均无需扣减。预算指针只在构造期间使用。
         *
         * @param[in] matrix 本对象借用的规范设备 CSR。
         * @param[in,out] workspaceBudget 可空的主机字节计数指针，仅用于本次显式 SpMV 暂存。
         * @pre 当前设备为矩阵设备，矩阵及其存储在资源使用期间保持有效。
         * @throws std::length_error 查询得到的工作区容量超过给定预算，或占位向量字节数溢出。
         * @throws CudaError 查询设备、分配或运行时操作失败。
         * @throws std::runtime_error cuSPARSE 句柄、描述符或暂存查询失败。
         */
        explicit SpmvResources(const CsrMatrix<T, I>& matrix, std::size_t* workspaceBudget = nullptr) :
            matrix_(matrix), input_(matrix.columnCount()), output_(matrix.rowCount()) {
            execution::check(cudaGetDevice(&device_), "cudaGetDevice");
            if (matrix.rowCount() && matrix.columnCount() && matrix.nonZeroCount()) {
                execution::createSparse(matrixDescriptor_, matrix);
                execution::check(cusparseCreateDnVec(inputDescriptor_.address(), input_.size(), input_.deviceData(),
                                                     execution::dataType<T>()),
                                 "cusparseCreateDnVec");
                execution::check(cusparseCreateDnVec(outputDescriptor_.address(), output_.size(), output_.deviceData(),
                                                     execution::dataType<T>()),
                                 "cusparseCreateDnVec");
                const auto bytes = spmvWorkspaceSize(view());
                if (workspaceBudget && bytes > *workspaceBudget) {
                    throw std::length_error("SpMV workspace exceeds device budget");
                }
                workspace_ = CudaBuffer<std::byte>(bytes);
                if (workspaceBudget) {
                    *workspaceBudget -= bytes;
                }
            }
        }

        /*!
         * @brief 借出乘法原语使用的非拥有执行视图。
         *
         * @details 将已关联的矩阵及资源句柄打包为默认流上的借用视图。
         * 视图的有效期受本对象和源矩阵共同约束，每次绑定及乘法调用应串行完成。
         *
         * @return 关联本实例及其矩阵的 SparseView。
         */
        execution::SparseView<T, I> view() const noexcept {
            return {matrix_,
                    handle_.get(),
                    matrixDescriptor_.get(),
                    inputDescriptor_.get(),
                    outputDescriptor_.get(),
                    workspace_.deviceData(),
                    device_,
                    nullptr};
        }

    private:
        const CsrMatrix<T, I>& matrix_; //!< 调用方持有的规范矩阵。
        Vector<T> input_; //!< 工作区查询使用的列维度占位向量。
        Vector<T> output_; //!< 工作区查询使用的行维度占位向量。
        mutable CudaBuffer<std::byte> workspace_; //!< 同一描述符组合所需的临时设备存储。
        execution::SparseHandle handle_; //!< 稀疏乘法的库句柄。
        execution::SparseDescriptor matrixDescriptor_; //!< 借用规范 CSR 存储的矩阵描述符。
        execution::VectorDescriptor inputDescriptor_; //!< 可重绑到本次输入的向量描述符。
        execution::VectorDescriptor outputDescriptor_; //!< 可重绑到本次输出的向量描述符。
        int device_{}; //!< 创建资源时的 CUDA 设备编号。
    };
} // namespace emberfield::operators
