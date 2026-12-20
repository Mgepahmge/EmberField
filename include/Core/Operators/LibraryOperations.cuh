/**
 * @file include/Core/Operators/LibraryOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供一次性 CUDA 数学库调用的组合原语。
 *
 * @details
 * 本文件在调用范围内创建支持高层运算的临时句柄、描述符及工作区。稀疏加法、转置和乘法在库要求的阶段顺序中处理形状和结构结果，完成后返回独立数据。
 * 文件中的 BLAS 包装每次在当前设备创建句柄，在默认流同步成功后返回，句柄随调用作用域释放。
 */
#pragma once
#include <Core/DataStructure/Execution/BufferTransfers.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/Operators/Dense.cuh>
#include <Core/Operators/Sparse/Checks.cuh>
#include <Core/Operators/Sparse/LibraryPhases.cuh>
#include <vector>

namespace emberfield::linalg {

    /**
     * @namespace emberfield::linalg::detail
     * @brief 提供线性代数内部的库调用与缓冲区操作。
     */
    namespace detail {
        using execution::BlasHandle;
        using execution::check;
        using execution::createSparse;
        using execution::dataType;
        using execution::DenseDescriptor;
        using execution::LegacyDescriptor;
        using execution::ProductDescriptor;
        using execution::SparseDescriptor;
        using execution::SparseHandle;
        using execution::VectorDescriptor;

        /*!
         * @brief 检查设备 CSR 的行内列号是否严格递增。
         *
         * @details 空行集合直接返回 true。非空时清零临时设备状态字，按索引宽度使用 32 位或 64
         * 位检查入口。启动检查后将状态复制到主机，重复列与无序列都返回 false。调用者已保证偏移、列范围及数组容量安全。
         *
         * @tparam I 满足 CsrIndex 的索引类型。
         * @param[in] rows CSR 行数。
         * @param[in] offsets 有效行偏移。
         * @param[in] columns 有效列索引。
         * @return 所有行的列号严格递增时为 true。
         * @throws CudaError 状态缓冲分配、清零、检查启动或状态读取失败。
         */
        template <CsrIndex I>
        bool canonicalPattern(std::size_t rows, const I* offsets, const I* columns) {
            EMBERFIELD_NVTX_SCOPE("emberfield::linalg::detail::canonicalPattern");
            if (!rows) {
                return true;
            }
            CudaBuffer<int> bad(1);
            device::check(cudaMemset(bad.deviceData(), 0, sizeof(int)));
            using DeviceIndex = std::conditional_t<sizeof(I) == 4, std::int32_t, std::int64_t>;
            operators::checks::ordered(rows, reinterpret_cast<const DeviceIndex*>(offsets),
                                       reinterpret_cast<const DeviceIndex*>(columns), bad.deviceData());
            device::check(cudaGetLastError());
            int result{};
            device::check(cudaMemcpy(&result, bad.deviceData(), sizeof(int), cudaMemcpyDeviceToHost));
            return result == 0;
        }

        /*!
         * @brief 检查设备实数数组是否全部有限。
         *
         * @details 空数组直接返回
         * true。对非空输入清零临时状态字，设备检查遍历所有值，然后只回读整数状态。可用于调用数学库前确认数值范围。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] count 元素数。
         * @param[in] values 当前设备上可访问的连续实数数组。
         * @return 数组不含 NaN 或无穷时为 true。
         * @throws CudaError 状态缓冲分配、清零、检查启动或状态读取失败。
         */
        template <Scalar T>
        bool finiteValues(std::size_t count, const T* values) {
            EMBERFIELD_NVTX_SCOPE("emberfield::linalg::detail::finiteValues");
            if (!count) {
                return true;
            }
            CudaBuffer<int> bad(1);
            device::check(cudaMemset(bad.deviceData(), 0, sizeof(int)));
            operators::checks::finiteKernel(count, values, bad.deviceData());
            device::check(cudaGetLastError());
            int result{};
            device::check(cudaMemcpy(&result, bad.deviceData(), sizeof(int), cudaMemcpyDeviceToHost));
            return result == 0;
        }

        /**
         * @struct emberfield::linalg::detail::SparseHostData
         * @brief 保存一次性稀疏库运算下载的主机 CSR 数组。
         *
         * @details 三个向量独立拥有数据。行偏移使用零基 int
         * 编号，末项等于列和值数组的长度。列和值逐项对应，显式零也可以占据结构槽。结果形状由调用者按原运算推得，可结合这些数组重新构造目标内存策略下的
         * CSR。
         *
         * @tparam T 满足 Scalar 的数值精度。
         */
        template <Scalar T>
        struct SparseHostData {
            std::vector<int> offsets_; //!< 零基 CSR 行偏移，长度为行数加一。
            std::vector<int> columns_; //!< 按 CSR 槽排列的零基列索引。
            std::vector<T> values_; //!< 与列索引一一对应的系数。
        };

        /*!
         * @brief 以临时 cuBLAS 句柄原位缩放设备向量。
         *
         * @details 计算 values[i]←alpha*values[i]。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] count 元素数。
         * @param[in] alpha 主机缩放系数。
         * @param[in,out] values 连续设备向量。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasScale
         */
        template <Scalar T>
        void blasScale(int count, T alpha, T* values) {
            BlasHandle handle;
            operators::dense::blasScale(handle.get(), count, alpha, values, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄执行设备向量累加。
         *
         * @details 以单位步长计算 y←y+alpha*x。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] count 元素数。
         * @param[in] alpha 主机缩放系数。
         * @param[in] x 连续设备输入。
         * @param[in,out] y 连续设备累加目标。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasAxpy
         */
        template <Scalar T>
        void blasAxpy(int count, T alpha, const T* x, T* y) {
            BlasHandle handle;
            operators::dense::blasAxpy(handle.get(), count, alpha, x, y, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄归约设备向量内积。
         *
         * @details 底层规约将主机结果写入局部标量，完成后可用于迭代系数。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] count 元素数。
         * @param[in] x 左设备向量。
         * @param[in] y 右设备向量。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @return 主机上的内积。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasDot
         */
        template <Scalar T>
        T blasDot(int count, const T* x, const T* y) {
            BlasHandle handle;
            return operators::dense::blasDot(handle.get(), count, x, y, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄计算设备向量范数。
         *
         * @details 转发范数选择及连续向量，返回同步获得的主机标量。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] count 元素数。
         * @param[in] x 连续设备向量。
         * @param[in] oneNorm 为真时取一范数，否则取二范数。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @return 主机上的范数。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasNorm
         */
        template <Scalar T>
        T blasNorm(int count, const T* x, bool oneNorm) {
            BlasHandle handle;
            return operators::dense::blasNorm(handle.get(), count, x, oneNorm, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄转置行主序矩阵。
         *
         * @details 委托稠密算子解释设备存储及转置后的维度。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] rows 原行数。
         * @param[in] columns 原列数。
         * @param[in] input 紧凑行主序设备输入。
         * @param[out] output 形状为 columns×rows 的独立行主序设备输出。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasTranspose
         */
        template <Scalar T>
        void blasTranspose(int rows, int columns, const T* input, T* output) {
            BlasHandle handle;
            operators::dense::blasTranspose(handle.get(), rows, columns, input, output, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄计算行主序矩阵向量乘积。
         *
         * @details 委托稠密算子处理列主视图，覆盖设备输出为 A*x。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] rows 矩阵行数。
         * @param[in] columns 矩阵列数。
         * @param[in] matrix 紧凑行主序设备矩阵。
         * @param[in] x 长度为 columns 的设备向量。
         * @param[out] y 长度为 rows 的独立设备输出。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasGemv
         */
        template <Scalar T>
        void blasGemv(int rows, int columns, const T* matrix, const T* x, T* y) {
            BlasHandle handle;
            operators::dense::blasGemv(handle.get(), rows, columns, matrix, x, y, nullptr);
        }

        /*!
         * @brief 以临时 cuBLAS 句柄计算行主序矩阵乘积。
         *
         * @details 构造时启用 CUBLAS_PEDANTIC_MATH，再交给稠密算子以转置视图计算 C=A*B。
         *
         * @tparam T 满足 Scalar 的实数精度。
         * @param[in] rows 左矩阵行数。
         * @param[in] columns 右矩阵列数。
         * @param[in] inner 两矩阵共有的内维度。
         * @param[in] a 形状为 rows×inner 的行主序左矩阵。
         * @param[in] b 形状为 inner×columns 的行主序右矩阵。
         * @param[out] c 形状为 rows×columns 的独立行主序输出。
         * @pre 尺寸、数组及别名满足对应稠密原语的契约，存储可由当前 CUDA 设备访问。
         * @throws CudaError 设备查询或默认流同步失败。
         * @throws std::runtime_error cuBLAS 创建、配置或计算失败。
         *
         * @see emberfield::operators::dense::blasGemm
         */
        template <Scalar T>
        void blasGemm(int rows, int columns, int inner, const T* a, const T* b, T* c) {
            BlasHandle handle(true);
            operators::dense::blasGemm(handle.get(), rows, columns, inner, a, b, c, nullptr);
        }

        /*!
         * @brief 用一次性 cuSPARSE 资源计算 CSR 矩阵向量乘积。
         *
         * @details 设矩阵为 m×k，建立借用原 CSR 数据的描述符，再将 x、y 分别绑定为 k 和 m
         * 个元素的稠密向量。以非转置模式查询默认 SpMV 算法的工作区字节数，分配临时设备缓冲后计算 y=A*x。
         *
         * @par 完成条件
         * alpha=1，beta=0，因此覆盖原有
         * y。矩阵结构与数值保持只读。句柄、三个描述符和临时缓冲仅在本次调用内持有。默认流同步后，输出仍在调用者的设备存储中。
         *
         * @tparam T 实数精度。
         * @tparam I 满足 CsrIndex 的结构索引类型。
         * @param[in] matrix 规范 CSR 矩阵。
         * @param[in] x 长度为矩阵列数的设备向量。
         * @param[out] y 长度为矩阵行数的独立设备输出。
         * @pre 所有存储属于当前设备，输出与输入独立，尺寸满足所选 cuSPARSE 算法要求。
         * @throws std::runtime_error cuSPARSE 调用失败。
         * @throws CudaError 设备资源操作或流同步失败。
         */
        template <Scalar T, CsrIndex I>
        void sparseMv(const CsrMatrix<T, I>& matrix, const T* x, T* y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::sparseMv", emberfield::NvtxColor::Cyan);
            SparseHandle handle;
            SparseDescriptor a;
            VectorDescriptor input, output;
            createSparse(a, matrix);
            check(cusparseCreateDnVec(input.address(), matrix.columnCount(), const_cast<T*>(x), dataType<T>()),
                  "cusparseCreateDnVec");
            check(cusparseCreateDnVec(output.address(), matrix.rowCount(), y, dataType<T>()), "cusparseCreateDnVec");
            const T alpha{1}, beta{};
            std::size_t bytes{};
            check(operators::sparse::spmvSize(handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, a.get(),
                                              input.get(), &beta, output.get(), dataType<T>(),
                                              CUSPARSE_SPMV_ALG_DEFAULT, &bytes),
                  "cusparseSpMV_bufferSize");
            CudaBuffer<std::byte> workspace(bytes);
            check(operators::sparse::spmv(handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, a.get(), input.get(),
                                          &beta, output.get(), dataType<T>(), CUSPARSE_SPMV_ALG_DEFAULT,
                                          workspace.data()),
                  "cusparseSpMV");
            check(cudaStreamSynchronize(nullptr), "cuSPARSE synchronize");
        }

        /*!
         * @brief 用一次性 cuSPARSE 资源计算 CSR 与行主序稠密矩阵的乘积。
         *
         * @details 对 m×k 的 CSR 矩阵，右操作数 B 为 k×columns，结果 C 为 m×columns。两份稠密描述符明确指定行主序和等于
         * columns 的行距，不需要转置视图。
         *
         * @par 执行顺序
         * 创建稀疏和稠密描述符，以非转置、alpha=1、beta=0 的配置查询工作区，分配本次设备暂存后调用 SpMM。结果直接覆盖
         * c，默认流同步完成后释放临时资源。
         *
         * @tparam T 实数精度。
         * @tparam I 满足 CsrIndex 的结构索引类型。
         * @param[in] matrix 规范 CSR 左矩阵。
         * @param[in] columns 右矩阵及结果的列数。
         * @param[in] b 紧凑行主序设备右矩阵。
         * @param[out] c 独立的紧凑行主序设备结果。
         * @pre 输入和输出可由当前设备访问，尺寸匹配且输出与输入独立。
         * @throws std::runtime_error cuSPARSE 调用失败。
         * @throws CudaError 设备资源操作或流同步失败。
         */
        template <Scalar T, CsrIndex I>
        void sparseMm(const CsrMatrix<T, I>& matrix, std::size_t columns, const T* b, T* c) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::sparseMm", emberfield::NvtxColor::Cyan);
            SparseHandle handle;
            SparseDescriptor a;
            DenseDescriptor input, output;
            createSparse(a, matrix);
            check(cusparseCreateDnMat(input.address(), matrix.columnCount(), columns, columns, const_cast<T*>(b),
                                      dataType<T>(), CUSPARSE_ORDER_ROW),
                  "cusparseCreateDnMat");
            check(cusparseCreateDnMat(output.address(), matrix.rowCount(), columns, columns, c, dataType<T>(),
                                      CUSPARSE_ORDER_ROW),
                  "cusparseCreateDnMat");
            const T alpha{1}, beta{};
            std::size_t bytes{};
            check(operators::sparse::spmmSize(handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                                              CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, a.get(), input.get(), &beta,
                                              output.get(), dataType<T>(), CUSPARSE_SPMM_ALG_DEFAULT, &bytes),
                  "cusparseSpMM_bufferSize");
            CudaBuffer<std::byte> workspace(bytes);
            check(operators::sparse::spmm(handle.get(), CUSPARSE_OPERATION_NON_TRANSPOSE,
                                          CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, a.get(), input.get(), &beta,
                                          output.get(), dataType<T>(), CUSPARSE_SPMM_ALG_DEFAULT, workspace.data()),
                  "cusparseSpMM");
            check(cudaStreamSynchronize(nullptr), "cuSPARSE synchronize");
        }

        /*!
         * @brief 计算两个规范 CSR 矩阵的稀疏和 A+beta*B。
         *
         * @details 使用 32 位结构的 GEAM2 入口，结果条目数最多为两个输入存储条目数之和。先按该上界检查结构计数范围。
         *
         * @par 结构与数值阶段
         * 1. 创建临时句柄和传统矩阵描述符，分配 m+1 个设备行偏移，按精度查询工作区大小。
         * 2. 使用同形输入的 CSR 结构生成结果行偏移和实际存储项数，再按该数量分配列和值。共用坐标只占一个结果结构槽。
         * 3. 若结果项数为正，调用对应精度的数值入口，取左系数 1、右系数
         * beta。结构阶段已经产生行偏移，零项结果跳过数值调用。
         * 4. 同步默认流后将三组结果下载到主机。返回值独立持有数组，上层再按需要构造目标设备矩阵。
         *
         * @tparam T 实数精度。
         * @param[in] a 规范的 32 位 CSR 左矩阵。
         * @param[in] b 与 a 同形的规范 32 位 CSR 右矩阵。
         * @param[in] beta 右矩阵的主机缩放系数。
         * @pre 输入结构有序且列唯一、维度能用 int 表示，数据位于当前设备。
         * @return 拥有行偏移、列号和数值的主机 CSR 数据。
         * @throws std::length_error 两输入条目数上界超出 int 范围。
         * @throws std::runtime_error cuSPARSE 调用失败。
         * @throws CudaError 设备资源操作、同步或下载失败。
         */
        template <Scalar T>
        SparseHostData<T> sparseAdd(const CsrMatrix<T, int>& a, const CsrMatrix<T, int>& b, T beta) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::sparseAdd", emberfield::NvtxColor::Cyan);
            if (a.nonZeroCount() > static_cast<std::size_t>(std::numeric_limits<int>::max()) - b.nonZeroCount()) {
                throw std::length_error("Sparse addition may exceed 32-bit structural range");
            }
            SparseHandle handle;
            LegacyDescriptor descriptor;
            check(cusparseCreateMatDescr(descriptor.address()), "cusparseCreateMatDescr");
            const int rows = static_cast<int>(a.rowCount()), columns = static_cast<int>(a.columnCount());
            const int countA = static_cast<int>(a.nonZeroCount()), countB = static_cast<int>(b.nonZeroCount());
            const T alpha{1};
            CudaBuffer<int> offsets(a.rowCount() + 1);
            std::size_t bytes{};
            if constexpr (std::same_as<T, float>) {
                check(operators::sparse::addSizeFloat(
                          handle.get(), rows, columns, &alpha, descriptor.get(), countA, a.deviceValues(),
                          a.rowOffsets().deviceData(), a.columnIndices().deviceData(), &beta, descriptor.get(), countB,
                          b.deviceValues(), b.rowOffsets().deviceData(), b.columnIndices().deviceData(),
                          descriptor.get(), nullptr, offsets.data(), nullptr, &bytes),
                      "cusparseScsrgeam2_bufferSizeExt");
            }
            else {
                check(operators::sparse::addSizeDouble(
                          handle.get(), rows, columns, &alpha, descriptor.get(), countA, a.deviceValues(),
                          a.rowOffsets().deviceData(), a.columnIndices().deviceData(), &beta, descriptor.get(), countB,
                          b.deviceValues(), b.rowOffsets().deviceData(), b.columnIndices().deviceData(),
                          descriptor.get(), nullptr, offsets.data(), nullptr, &bytes),
                      "cusparseDcsrgeam2_bufferSizeExt");
            }
            CudaBuffer<std::byte> workspace(bytes);
            int count{};
            check(operators::sparse::addNonzeros(
                      handle.get(), rows, columns, descriptor.get(), countA, a.rowOffsets().deviceData(),
                      a.columnIndices().deviceData(), descriptor.get(), countB, b.rowOffsets().deviceData(),
                      b.columnIndices().deviceData(), descriptor.get(), offsets.data(), &count, workspace.data()),
                  "cusparseXcsrgeam2Nnz");
            CudaBuffer<int> indices(static_cast<std::size_t>(count));
            CudaBuffer<T> values(static_cast<std::size_t>(count));
            if (count > 0) {
                if constexpr (std::same_as<T, float>) {
                    check(operators::sparse::addFloat(
                              handle.get(), rows, columns, &alpha, descriptor.get(), countA, a.deviceValues(),
                              a.rowOffsets().deviceData(), a.columnIndices().deviceData(), &beta, descriptor.get(),
                              countB, b.deviceValues(), b.rowOffsets().deviceData(), b.columnIndices().deviceData(),
                              descriptor.get(), values.data(), offsets.data(), indices.data(), workspace.data()),
                          "cusparseScsrgeam2");
                }
                else {
                    check(operators::sparse::addDouble(
                              handle.get(), rows, columns, &alpha, descriptor.get(), countA, a.deviceValues(),
                              a.rowOffsets().deviceData(), a.columnIndices().deviceData(), &beta, descriptor.get(),
                              countB, b.deviceValues(), b.rowOffsets().deviceData(), b.columnIndices().deviceData(),
                              descriptor.get(), values.data(), offsets.data(), indices.data(), workspace.data()),
                          "cusparseDcsrgeam2");
                }
            }
            check(cudaStreamSynchronize(nullptr), "cuSPARSE synchronize");
            return {hostCopy(offsets), hostCopy(indices), hostCopy(values)};
        }

        /*!
         * @brief 对规范的 32 位 CSR 执行带数值的转置。
         *
         * @details 从 m×k 的源矩阵生成 k×m 的结果。使用数值型 CSR 到 CSC
         * 转换，原矩阵的列偏移在逻辑转置后成为结果行偏移，原行下标成为结果列号。输出偏移有 k+1
         * 项，列号和值分别保留原条目数。
         *
         * @par 资源与写回
         * 创建临时句柄和设备输出，先查询转换工作区，再按零基索引执行转换。同步默认流并下载所有输出数组。调用者保留交换后的矩阵形状，按目标索引与存储策略构造结果。
         *
         * @tparam T 实数精度。
         * @param[in] matrix 含存储条目的规范 32 位 CSR 输入。
         * @pre 矩阵在当前设备，各维度及条目数可由 int 表示。
         * @return 可用作转置 CSR 的主机数组。
         * @throws std::runtime_error cuSPARSE 调用失败。
         * @throws CudaError 设备资源操作、同步或下载失败。
         */
        template <Scalar T>
        SparseHostData<T> sparseTranspose(const CsrMatrix<T, int>& matrix) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::sparseTranspose", emberfield::NvtxColor::Cyan);
            SparseHandle handle;
            CudaBuffer<int> offsets(matrix.columnCount() + 1), indices(matrix.nonZeroCount());
            CudaBuffer<T> values(matrix.nonZeroCount());
            const auto rows = static_cast<int>(matrix.rowCount()), columns = static_cast<int>(matrix.columnCount());
            const auto count = static_cast<int>(matrix.nonZeroCount());
            std::size_t bytes{};
            check(operators::sparse::transposeSize(
                      handle.get(), rows, columns, count, matrix.deviceValues(), matrix.rowOffsets().deviceData(),
                      matrix.columnIndices().deviceData(), values.data(), offsets.data(), indices.data(), dataType<T>(),
                      CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &bytes),
                  "cusparseCsr2cscEx2_bufferSize");
            CudaBuffer<std::byte> workspace(bytes);
            check(operators::sparse::transpose(
                      handle.get(), rows, columns, count, matrix.deviceValues(), matrix.rowOffsets().deviceData(),
                      matrix.columnIndices().deviceData(), values.data(), offsets.data(), indices.data(), dataType<T>(),
                      CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, workspace.data()),
                  "cusparseCsr2cscEx2");
            check(cudaStreamSynchronize(nullptr), "cuSPARSE synchronize");
            return {hostCopy(offsets), hostCopy(indices), hostCopy(values)};
        }

        /*!
         * @brief 分阶段计算规范 32 位 CSR 矩阵的乘积 A*B。
         *
         * @details 使用 cuSPARSE 默认 SpGEMM 算法，以非转置模式和系数 alpha=1、beta=0 计算乘积。设 A 为 m×k、B 为
         * k×n，输出描述符首先记录 m×n 的尺寸、零条目和空数据指针。
         *
         * @par 工作估算、计算与装配
         * 1. 建立两份输入 CSR 描述符、空结果描述符和 SpGEMM
         * 过程描述符。工作估算先用空缓冲查询字节数，再分配并实际执行估算。
         * 2.
         * 加载同一过程描述符，先查询计算阶段暂存大小，再分配第二个缓冲执行计算。估算与计算资源保持有效，供后续阶段继续使用。
         * 3. 读取结果描述符给出的实际条目数，检查能否用 int 表示。分配 m+1
         * 项行偏移和对应列、值，重绑结果描述符的设备指针。
         * 4. 使用复制阶段将库内计算结果物化到实存储。默认流同步后下载三组数组。
         *
         * @par 数据所有权
         * 输入矩阵仅借用，两个工作区和各描述符均为本次调用资源。返回的主机数组由调用者独立持有，尺寸从原操作数推得。
         *
         * @tparam T 实数精度。
         * @param[in] a 规范的 32 位 CSR 左矩阵。
         * @param[in] b 内维度与 a 匹配的规范 32 位 CSR 右矩阵。
         * @pre 非空输入位于当前设备，形状、索引及计数满足该 SpGEMM 入口要求。
         * @return 乘积的主机 CSR 行偏移、列号和数值。
         * @throws std::length_error 结果存储项数不能用 int 表示。
         * @throws std::runtime_error cuSPARSE 调用失败。
         * @throws CudaError 设备资源操作、同步或下载失败。
         *
         * @code{.cpp}
         * // a 和 b 是当前设备上内维度匹配的规范 CSR。
         * const auto product = sparseGemm(a, b);
         * const auto rows = a.rowCount();
         * const auto columns = b.columnCount();
         * const auto stored = product.values_.size();
         * // 按 rows、columns 和返回的三组主机数组构造目标矩阵。
         * @endcode
         */
        template <Scalar T>
        SparseHostData<T> sparseGemm(const CsrMatrix<T, int>& a, const CsrMatrix<T, int>& b) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::sparseGemm", emberfield::NvtxColor::Cyan);
            SparseHandle handle;
            SparseDescriptor left, right, output;
            createSparse(left, a);
            createSparse(right, b);
            check(cusparseCreateCsr(output.address(), a.rowCount(), b.columnCount(), 0, nullptr, nullptr, nullptr,
                                    CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dataType<T>()),
                  "cusparseCreateCsr");
            ProductDescriptor product;
            check(cusparseSpGEMM_createDescr(product.address()), "cusparseSpGEMM_createDescr");
            const T alpha{1}, beta{};
            constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
            constexpr auto algorithm = CUSPARSE_SPGEMM_DEFAULT;
            const auto estimationContext = std::string("cusparseSpGEMM_workEstimation [m=") +
                std::to_string(a.rowCount()) + ", k=" + std::to_string(a.columnCount()) +
                ", n=" + std::to_string(b.columnCount()) + ", nnzA=" + std::to_string(a.nonZeroCount()) +
                ", nnzB=" + std::to_string(b.nonZeroCount()) + "]";
            std::size_t bytes1{}, bytes2{};
            check(operators::sparse::productEstimate(handle.get(), op, op, &alpha, left.get(), right.get(), &beta,
                                                     output.get(), dataType<T>(), algorithm, product.get(), &bytes1,
                                                     nullptr),
                  estimationContext.c_str());
            CudaBuffer<std::byte> workspace1(bytes1);
            check(operators::sparse::productEstimate(handle.get(), op, op, &alpha, left.get(), right.get(), &beta,
                                                     output.get(), dataType<T>(), algorithm, product.get(), &bytes1,
                                                     workspace1.data()),
                  estimationContext.c_str());
            check(operators::sparse::productCompute(handle.get(), op, op, &alpha, left.get(), right.get(), &beta,
                                                    output.get(), dataType<T>(), algorithm, product.get(), &bytes2,
                                                    nullptr),
                  "cusparseSpGEMM_compute");
            CudaBuffer<std::byte> workspace2(bytes2);
            check(operators::sparse::productCompute(handle.get(), op, op, &alpha, left.get(), right.get(), &beta,
                                                    output.get(), dataType<T>(), algorithm, product.get(), &bytes2,
                                                    workspace2.data()),
                  "cusparseSpGEMM_compute");
            std::int64_t rows{}, columns{}, count{};
            check(cusparseSpMatGetSize(output.get(), &rows, &columns, &count), "cusparseSpMatGetSize");
            if (!std::in_range<int>(count)) {
                throw std::length_error("Sparse product exceeds 32-bit structural index range");
            }
            CudaBuffer<int> offsets(a.rowCount() + 1), indices(static_cast<std::size_t>(count));
            CudaBuffer<T> values(static_cast<std::size_t>(count));
            check(cusparseCsrSetPointers(output.get(), offsets.data(), indices.data(), values.data()),
                  "cusparseCsrSetPointers");
            check(operators::sparse::productCopy(handle.get(), op, op, &alpha, left.get(), right.get(), &beta,
                                                 output.get(), dataType<T>(), algorithm, product.get()),
                  "cusparseSpGEMM_copy");
            check(cudaStreamSynchronize(nullptr), "cuSPARSE synchronize");
            return {hostCopy(offsets), hostCopy(indices), hostCopy(values)};
        }
    } // namespace detail
} // namespace emberfield::linalg
