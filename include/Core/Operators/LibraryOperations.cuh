/**
 * @file include/Core/Operators/LibraryOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供一次性 CUDA 数学库调用的组合原语。
 *
 * @details
 * 本文件在调用范围内创建支持高层运算的临时句柄、描述符及工作区。稀疏加法、转置和乘法在库要求的阶段顺序中处理形状和结构结果，完成后返回独立数据。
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
     * @brief 提供线性代数内部设备管理、库调用与结果传输设施。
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
         * @brief 在GPU检查行内严格列序，不缓存来源指针或数值状态。
         * @tparam I 有符号CSR索引。
         * @param[in] rows 行数。
         * @param[in] offsets 合法CSR偏移。
         * @param[in] columns 合法列数组。
         * @pre 当前设备正确，输入已完成且可设备访问。
         * @return 有序唯一为true，重复或无序为false；空矩阵为true。
         * @code
         * auto sorted = canonicalPattern(n, rp, ci);
         * @endcode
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
         * @brief 在GPU检查浮点数组有限性，只下载一个状态。
         * @tparam T Scalar精度。
         * @param[in] count 元素数。
         * @param[in] values 设备数组。
         * @pre 当前设备正确且数组已完成。
         * @return 全部有限为true；空数组为true。
         * @code
         * auto finite = finiteValues(n, values);
         * @endcode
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
         * @brief 保存 cuSPARSE 生成的主机端 CSR 结果，结构索引使用 int。
         * @tparam T 浮点精度。
         * @code
         * SparseHostData<double> result;
         * @endcode
         */
        template <Scalar T>
        struct SparseHostData {
            std::vector<int> offsets_; //!< 按行排列的偏移。
            std::vector<int> columns_; //!< 非零元素列索引。
            std::vector<T> values_; //!< 非零元素数值。
        };

        /*!
         * @brief 缩放设备数据。
         *
         * @param[in] count 元素数。
         *
         * @param[in] alpha 系数。
         *
         * @param[in] values 设备数据。
         * @pre count 非负，地址有效，当前设备正确。
         *
         * @note 无返回值。
         * @code
         * blasScale(3, 2.0, pointer);
         * @endcode
         */
        template <Scalar T>
        void blasScale(int count, T alpha, T* values) {
            BlasHandle handle;
            operators::dense::blasScale(handle.get(), count, alpha, values, nullptr);
        }
        /*!
         * @brief 累加 alpha*x 到 y。
         * @param[in] count 元素数。
         * @param[in] alpha 系数。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 地址有效且所属当前设备。
         * @note 无返回值。
         * @code
         * blasAxpy(3, 2.0, x, y);
         * @endcode
         */
        template <Scalar T>
        void blasAxpy(int count, T alpha, const T* x, T* y) {
            BlasHandle handle;
            operators::dense::blasAxpy(handle.get(), count, alpha, x, y, nullptr);
        }
        /*!
         * @brief 计算点积。
         * @param[in] count 元素数。
         * @param[in] x 输入。
         * @param[in] y 输入。
         * @pre 地址有效且所属当前设备。
         * @return 点积。
         * @code
         * auto value = blasDot(3, x, y);
         * @endcode
         */
        template <Scalar T>
        T blasDot(int count, const T* x, const T* y) {
            BlasHandle handle;
            return operators::dense::blasDot(handle.get(), count, x, y, nullptr);
        }
        /*!
         * @brief 计算范数。
         * @param[in] count 元素数。
         * @param[in] x 输入。
         * @param[in] oneNorm 是否计算一范数。
         * @pre 地址有效且所属当前设备。
         * @return 范数。
         * @code
         * auto value = blasNorm(3, x, false);
         * @endcode
         */
        template <Scalar T>
        T blasNorm(int count, const T* x, bool oneNorm) {
            BlasHandle handle;
            return operators::dense::blasNorm(handle.get(), count, x, oneNorm, nullptr);
        }
        /*!
         * @brief 转置行主序矩阵。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] input 输入。
         * @param[out] output 输出。
         * @pre 维度正且地址有效，输入输出不重叠。
         * @note 无返回值。
         * @code
         * blasTranspose(2, 3, a, b);
         * @endcode
         */
        template <Scalar T>
        void blasTranspose(int rows, int columns, const T* input, T* output) {
            BlasHandle handle;
            operators::dense::blasTranspose(handle.get(), rows, columns, input, output, nullptr);
        }
        /*!
         * @brief 计算行主序矩阵向量积。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] matrix 矩阵。
         * @param[in] x 向量。
         * @param[out] y 输出。
         * @pre 维度正且地址有效。
         * @note 无返回值。
         * @code
         * blasGemv(2, 3, a, x, y);
         * @endcode
         */
        template <Scalar T>
        void blasGemv(int rows, int columns, const T* matrix, const T* x, T* y) {
            BlasHandle handle;
            operators::dense::blasGemv(handle.get(), rows, columns, matrix, x, y, nullptr);
        }
        /*!
         * @brief 计算行主序矩阵乘积。
         * @param[out] rows 结果行数。
         * @param[out] columns 结果列数。
         * @param[in] inner 内维度。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @param[out] c 输出。
         * @pre 维度正且地址有效。
         * @note 无返回值。
         * @code
         * blasGemm(2, 4, 3, a, b, c);
         * @endcode
         */
        template <Scalar T>
        void blasGemm(int rows, int columns, int inner, const T* a, const T* b, T* c) {
            BlasHandle handle(true);
            operators::dense::blasGemm(handle.get(), rows, columns, inner, a, b, c, nullptr);
        }
        /*!
         * @brief 使用临时 cuSPARSE 资源完成一次稀疏矩阵向量乘。
         *
         * @details
         * 创建矩阵描述符及输入输出向量描述符，按固定 alpha 和 beta
         * 查询并分配工作区。在默认流执行稀疏乘法，同步后释放本次描述符和句柄。
         *
         * 该接口用于独立单次操作，反复迭代时可以改由已持有资源的 SpMV
         * 入口。输入和输出均为设备数组，描述符借用它们到同步完成。
         *
         * @tparam T 实数标量类型，满足 Scalar 约束。
         * @tparam I 有符号 CSR 行偏移和列索引类型，满足 CsrIndex。
         * @param[in] matrix 已规范化的设备 CSR。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 非零矩阵及指针属于当前设备。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * sparseMv(matrix, x, y);
         * @endcode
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
         * @brief 使用临时 cuSPARSE 资源完成 CSR 与行主序矩阵乘法。
         *
         * @details
         * 为 CSR 左矩阵和行主序稠密操作数建立描述符，查询本次 SpMM 的工作区并计算结果。输入的内维来自 CSR
         * 列数，输出行数来自 CSR 行数， 两份稠密矩阵采用相同的列数。
         *
         * 结果直接写入目标设备数组，返回前默认流已检查完成，调用期临时资源随后释放。
         *
         * @tparam T 实数标量类型，满足 Scalar 约束。
         * @tparam I 有符号 CSR 行偏移和列索引类型，满足 CsrIndex。
         * @param[in] matrix 已规范化 CSR。
         * @param[in] columns 右矩阵列数。
         * @param[in] b 右矩阵。
         * @param[out] c 输出。
         * @pre 非零矩阵及指针属于当前设备。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * sparseMm(matrix, 3, b, c);
         * @endcode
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
         * @brief 在规范的 32 位 CSR 上计算 a+βb。
         *
         * @details
         * 用库查询临时空间并先确定结果模式及非零数，再建立输出列与值的设备存储。数值阶段应用对应精度的稀疏加法，将重复结构位置合并为输出条目。
         *
         * 同步后下载行偏移、列和数值，由上层恢复目标策略和索引宽度。结构条目上限在运算前检查，避免库接口的 32
         * 位计数溢出。
         *
         * @tparam T 实数标量类型，满足 Scalar 约束。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @param[in] beta 右矩阵系数。
         * @pre 形状相同，结构有序且无重复，索引为 int。
         * @return 主机结果。
         *
         * @code{.cpp}
         * auto result = sparseAdd(a, b, 1.0);
         * @endcode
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
         * @brief 用 cuSPARSE 对规范 CSR 进行数值转置。
         *
         * @details
         * 按原列数分配转置后的偏移数组，按照原条目数分配列和值。查询 CSR 到 CSC
         * 转换所需字节，再生成带实际系数的转置结构。
         *
         * 设备运算完成后下载输出数组。由调用者根据交换后的形状与目标内存策略将数组构造成独立矩阵。
         *
         * @tparam T 实数标量类型，满足 Scalar 约束。
         * @param[in] matrix 规范化 int 索引矩阵。
         * @pre 非零且属于当前设备。
         * @return 主机结果。
         *
         * @code{.cpp}
         * auto result = sparseTranspose(matrix);
         * @endcode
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
         * @brief 通过 cuSPARSE 的阶段接口计算规范 CSR 乘积。
         *
         * @details
         * 构建左右 CSR
         * 描述符及初始空结果描述符。依次查询并执行工作估算、查询并执行计算，再读取输出行、列和非零数。随后绑定实际输出缓冲并完成复制阶段。
         *
         * 中间工作区由本次调用持有，输出结构容量须适配 32 位索引；同步后返回主机 CSR，外层可按所需策略重新构造。
         *
         * @tparam T 实数标量类型，满足 Scalar 约束。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @pre 内维度匹配，规范化的非零 int 索引矩阵属于当前设备。
         * @return 主机结果。
         *
         * @code{.cpp}
         * auto result = sparseGemm(a, b);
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
