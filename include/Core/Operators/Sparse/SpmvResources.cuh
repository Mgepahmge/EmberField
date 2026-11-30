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
     * @brief 拥有对固定设备 CSR 重复执行 SpMV 所需的库资源。
     *
     * @details 构造时借用规范 CSR，在其设备上建立 cuSPARSE 句柄、矩阵描述符和两份向量描述符。
     * 初始设备向量为缓冲区查询提供合法数据地址。工作区在构造期间确定容量，后续每次乘法只重绑实际输入和输出的地址。
     * 结构为空时执行原语直接清零输出，无需为矩阵建立描述符。
     *
     * 资源的生命周期由对象管理，矩阵由调用方持有。借出的视图依赖固定的矩阵存储和描述符。
     * 多次乘法应串行使用同一实例，直到运算完成才允许再次使用描述符或释放资源。
     * 构造失败时已经获取的资源由 RAII 成员释放。
     *
     * @tparam T 矩阵和向量的实数类型，支持单精度与双精度。
     * @tparam I 矩阵行偏移及列索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // matrix 是当前设备上的规范 CSR，x 与 y 已按列数和行数分配。
     * emberfield::operators::SpmvResources resources(matrix);
     * emberfield::operators::multiply(resources.view(), x, y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    class SpmvResources {
    public:
        /*!
         * @brief 依照规范 CSR 准备一次可反复使用的稀疏乘法资源。
         *
         * @details
         * 先按照矩阵的行列维度分配占位向量。非空模式绑定矩阵、输入和输出描述符并查询 SpMV
         * 所需字节数。成功后视图可用于同一矩阵的设备乘法；空模式由 Operator 直接处理零结果。
         *
         * 资源所有者保存矩阵借用，不会更新矩阵快照。部分构造失败由已建立的各个 RAII 成员负责回收资源。
         * @param[in] matrix 设备上的规范 CSR，生命周期须覆盖本执行资源。
         * @pre 调用前已选择矩阵所在设备，且结构和存储固定。
         * @throws CudaError 查询设备、分配或运行时操作失败。
         * @throws std::runtime_error cuSPARSE 描述符或工作区查询失败。
         *
         * @code{.cpp}
         * SpmvResources<double, int> resources(matrix);
         * @endcode
         */
        explicit SpmvResources(const CsrMatrix<T, I>& matrix) :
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
                workspace_ = CudaBuffer<std::byte>(spmvWorkspaceSize(view()));
            }
        }

        /*!
         * @brief 借出可供 SpMV 原语使用的执行视图。
         * @pre 视图仅在源矩阵与资源存活且未发生并发重绑时有效。
         * @return 不携带所有权的 SparseView，所借资源均由本实例及源矩阵保持。
         *
         * @code{.cpp}
         * auto view = resources.view();
         * @endcode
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
