/**
 * @file include/Core/Operators/Sparse/Fsai.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提交 FSAI 模式计数和逐行构造。
 *
 * @details 按矩阵阶数配置计数与因子构造 kernel，为 float 和 double 系数提供重载。
 * 两个提交入口借用设备缓冲区，由调用方安排扫描及状态检查。
 * 转置入口在设备上物化独立 CSR，供后续使用非转置 SpMV 的执行计划绑定。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/Operators/Sparse/CsrFactory.cuh>
#include <Core/Operators/Sparse/LibraryPhases.cuh>

/**
 * @namespace emberfield::operators::fsai
 * @brief 提供设备因子准备所需的 CUDA 启动和 CSR 转置入口。
 *
 * @details 构造阶段使用当前设备的默认流。提交入口只报告启动错误，
 * 数值状态和输出可用性由调用方在建立流依赖或同步后确认。
 */
namespace emberfield::operators::fsai {
    inline constexpr int maxRowEntries = 16; //!< 每行包含对角的最大模式宽度。

    /*!
     * @brief 提交单精度输入的因子模式计数。
     *
     * @details 一个线程统计一行，使用 128 线程的一维线程块。网格受启动上限约束时，
     * 各线程按网格跨度继续处理剩余行。计入对角和至多 width - 1 个严格下三角非零项，
     * 并在计数数组末尾写入零。对完整数组执行排他扫描即可得到因子偏移及总项数。
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] width 因子行宽上限，含对角，范围为 1 至 maxRowEntries。
     * @param[in] offsets 长度为 rows + 1 的设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 与 columns 逐项对应的单精度系数。
     * @param[in] wide 为真时输入结构为有符号 64 位索引，否则为有符号 32 位索引。
     * @param[out] counts 长度为 rows + 1 的独立设备计数数组。
     * @pre 当前设备与所有数组一致，输入应在默认流消费前就绪，缓冲区保持有效直至 kernel 完成。
     * @throws CudaError CUDA 启动失败。
     * @note 调用返回时 kernel 可能仍在执行。后续扫描可提交到同一默认流。
     */
    void count(int rows, int width, const void* offsets, const void* columns, const float* values, bool wide,
               int* counts);
    /*!
     * @brief 提交双精度输入的因子模式计数。
     *
     * @details 与单精度重载共用启动及输出布局。根据双精度系数判断显式零，
     * 偏移、列索引与计数的表示方式保持相同。
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] width 因子行宽上限，含对角，范围为 1 至 maxRowEntries。
     * @param[in] offsets 长度为 rows + 1 的设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 与 columns 逐项对应的双精度系数。
     * @param[in] wide 为真时输入结构为有符号 64 位索引，否则为有符号 32 位索引。
     * @param[out] counts 长度为 rows + 1 的独立设备计数数组，末项写零。
     * @pre 设备、输入就绪及生存期要求与单精度重载一致。
     * @throws CudaError CUDA 启动失败。
     */
    void count(int rows, int width, const void* offsets, const void* columns, const double* values, bool wide,
               int* counts);

    /*!
     * @brief 提交单精度 FSAI 因子的逐行构造。
     *
     * @details 一个 warp 构造一行，线程块内的四个 warp 使用独立共享暂存。
     * 输入行号、两个因子偏移和正对角倒数共同确定每行的候选模式和输出范围。
     * kernel 在 double 中分解和回代，成功条目转换成 float 并写入调用方分配的设备 CSR 数组。
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] offsets 长度为 rows + 1 的规范设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 有限的单精度矩阵系数。
     * @param[in] inverse 长度为 rows 的单精度正对角倒数。
     * @param[in] wide 为真时输入结构为有符号 64 位索引，否则为有符号 32 位索引。
     * @param[in] factorOffsets 长度为 rows + 1 的 32 位偏移，由同一矩阵的模式计数排他扫描得到。
     * @param[out] factorColumns 容量为因子总项数的设备列索引。
     * @param[out] factorValues 容量为因子总项数的单精度设备系数。
     * @param[in,out] status 已清零的独立设备状态字，局部数值失败时写 1。
     * @pre 当前设备与所有缓冲区一致，输入在默认流消费前就绪。设备访问完成前保持全部缓冲区有效。
     * @throws CudaError CUDA 启动失败。
     * @warning kernel 完成且状态为零后方可消费输出。发生局部失败时输出可能已部分写入。
     */
    void build(int rows, const void* offsets, const void* columns, const float* values, const float* inverse, bool wide,
               const int* factorOffsets, int* factorColumns, float* factorValues, int* status);
    /*!
     * @brief 提交双精度 FSAI 因子的逐行构造。
     *
     * @details 与单精度重载共用排列、分解与启动策略。逆对角和输出因子以 double 存储，
     * 与局部分解和回代使用同一实数精度。失败状态由调用方在设备计算完成后检查。
     *
     * @param[in] rows 正的矩阵阶数。
     * @param[in] offsets 长度为 rows + 1 的规范设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 有限的双精度矩阵系数。
     * @param[in] inverse 长度为 rows 的双精度正对角倒数。
     * @param[in] wide 为真时输入结构为有符号 64 位索引，否则为有符号 32 位索引。
     * @param[in] factorOffsets 长度为 rows + 1 的 32 位偏移，由同一矩阵的模式计数排他扫描得到。
     * @param[out] factorColumns 容量为因子总项数的设备列索引。
     * @param[out] factorValues 容量为因子总项数的双精度设备系数。
     * @param[in,out] status 已清零的独立设备状态字，局部数值失败时写 1。
     * @pre 设备、输入就绪及生存期要求与单精度重载一致。
     * @throws CudaError CUDA 启动失败。
     */
    void build(int rows, const void* offsets, const void* columns, const double* values, const double* inverse,
               bool wide, const int* factorOffsets, int* factorColumns, double* factorValues, int* status);

    /*!
     * @brief 在当前设备上生成 FSAI 方阵因子的独立 CSR 转置。
     *
     * @details 为转置准备行偏移、列索引和系数数组，借助 cuSPARSE 的数值 CSR 转 CSC
     * 接口提交转换。原矩阵的 CSC 列偏移与行索引直接用作转置 CSR 的行偏移和列索引，
     * 系数随条目重排。转换完成后同步默认流并把数组移交给返回矩阵。
     *
     * @par 资源与预算
     * 本函数拥有临时 cuSPARSE 句柄和转置暂存，返回矩阵独立拥有三组输出数组。
     * 目标数组的字节由调用方事先扣取。本函数只扣显式转置暂存，先查容量并扣账再分配。
     * 扣账后的失败可能消耗余额，临时资源由 RAII 释放。
     *
     * @tparam T 系数精度，支持 float 和 double。
     * @param[in] matrix 非空规范设备 CSR 方阵，使用 32 位索引。
     * @param[in,out] remaining 可用于显式转置暂存的剩余字节数。
     * @pre 当前设备与 matrix 一致，输入就绪，阶数与存储项数可用 int 表示，输出数组容量已计入预算。
     * @return 同设备上独立拥有行偏移、列索引和系数的转置矩阵，存储项数与原矩阵一致。
     * @throws std::length_error 转置暂存超过剩余预算或输出 CSR 尺寸超出索引范围。
     * @throws std::invalid_argument 输出 CSR 校验失败。
     * @throws CudaError 设备分配、同步或输出校验失败。
     * @throws std::runtime_error cuSPARSE 句柄创建、暂存查询或数值转换失败。
     */
    template <linalg::Scalar T>
    CsrMatrix<T, int> transpose(const CsrMatrix<T, int>& matrix, std::size_t& remaining) {
        const int n = static_cast<int>(matrix.rowCount());
        const int nnz = static_cast<int>(matrix.nonZeroCount());
        execution::SparseHandle handle;
        CudaBuffer<int> offsets(matrix.rowCount() + 1), columns(nnz);
        CudaBuffer<T> values(nnz);
        std::size_t bytes{};
        constexpr auto type = execution::dataType<T>();
        execution::check(sparse::transposeSize(handle.get(), n, n, nnz, matrix.deviceValues(),
                                               matrix.rowOffsets().deviceData(), matrix.columnIndices().deviceData(),
                                               values.deviceData(), offsets.deviceData(), columns.deviceData(), type,
                                               CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1,
                                               &bytes),
                         "FSAI transpose workspace");
        if (bytes > remaining) {
            throw std::length_error("FSAI transpose exceeds device budget");
        }
        remaining -= bytes;
        CudaBuffer<std::byte> workspace(bytes);
        execution::check(sparse::transpose(handle.get(), n, n, nnz, matrix.deviceValues(),
                                           matrix.rowOffsets().deviceData(), matrix.columnIndices().deviceData(),
                                           values.deviceData(), offsets.deviceData(), columns.deviceData(), type,
                                           CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1,
                                           workspace.deviceData()),
                         "FSAI transpose");
        execution::check(cudaStreamSynchronize(nullptr), "FSAI transpose synchronize");
        return makeDeviceCsr(matrix.columnCount(), matrix.rowCount(), std::move(offsets), std::move(columns),
                             std::move(values));
    }
} // namespace emberfield::operators::fsai
