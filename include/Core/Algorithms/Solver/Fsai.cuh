/**
 * @file include/Core/Algorithms/Solver/Fsai.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造固定模式 FSAI 因子并应用两次稀疏乘法。
 *
 * @details 面向对称正定系统，以稀疏下三角因子 G 构造近似逆 GᵀG。
 * 准备阶段从规范 CSR 校验对角和对称性，按截断的一跳邻接为各行确定模式，
 * 再将局部求解结果及其显式转置存入两份设备 CSR。
 *
 * 应用阶段借用调用方已经绑定这两份 CSR 的 SpMV 资源和中间向量，
 * 依次完成前向乘积和转置乘积。因子、视图持有者与工作向量的复用周期由调用方管理。
 *
 * @see emberfield::algorithms::fsai::buildFactors
 * @see emberfield::algorithms::fsai::apply
 */
#pragma once
#include <Core/Algorithms/Solver/LocalBlock.cuh>
#include <Core/Operators/Sparse/Fsai.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>

/**
 * @namespace emberfield::algorithms::fsai
 * @brief 组织固定一跳 FSAI 的因子准备与应用步骤。
 *
 * @details 通过 Core 算子执行设备计数、局部因子构造、CSR 转置及 SpMV。
 * 构造入口返回独立的因子矩阵，应用入口借用已准备的资源。
 */
namespace emberfield::algorithms::fsai {
    /*!
     * @brief 在分配前核算一组元素占用的设备字节数。
     *
     * @details 先检查 count 与 itemBytes 的积能否由 std::size_t 表示，再与当前余额比较。
     * 零字节扣减保留原余额。此函数只更新计量值，实际分配由调用方完成。
     *
     * @param[in,out] remaining 当前候选构造的剩余字节数。
     * @param[in] count 此次计量的元素个数。
     * @param[in] itemBytes 每个元素占用的字节数。
     * @throws std::length_error 字节乘积溢出或超过余额。此时保留原余额。
     */
    inline void reserve(std::size_t& remaining, std::size_t count, std::size_t itemBytes) {
        const auto bytes = emberfield::detail::checkedProduct(count, itemBytes);
        if (bytes > remaining) {
            throw std::length_error("FSAI setup exceeds device budget");
        }
        remaining -= bytes;
    }

    /*!
     * @brief 在矩阵设备上构造 G 与 Gᵀ 的规范 CSR。
     *
     * @details 设 S_i 为第 i 行选出的严格下三角邻居加上 i 自身，按列号升序排列。
     * 以 A[S_i,S_i] 的局部 Cholesky 因子 L_i 解 L_iᵀg = e_last，将 g 的分量按 S_i 散布到 G 的第 i 行。
     * 这相当于取 L_i⁻¹ 的末行。在只有对角的模式下，该行只有 1/sqrt(A_ii)。
     * 保留完整下三角模式时，精确算术下 G 为全局 Cholesky 因子的逆。
     *
     * @par 准备顺序与设备读写
     * 1. 核对 32 位扫描和转置容量，提取正对角倒数，并逐项比较存储系数与其转置位置的值。
     *    缺失的对应项按零比较，比较采用数值精确相等。
     * 2. 统计各行模式长度，对 n + 1 项计数执行排他扫描。计数末尾为零，
     *    扫描末项因此给出因子总项数，用来分配列索引及系数数组。
     * 3. 每行从输入 CSR 的直接邻居中选取至多 width - 1 个非零下三角项，
     *    按绝对系数除以两端对角的几何平均值排序，同分先保留较小列号。
     *    各行独立构造局部系统并写入自己的因子段。
     * 4. 回读局部分解状态，成功后接管 G 的设备数组并生成独立的设备 CSR 转置。
     *    容量和数值检查回读标量，构造过程中矩阵与因子数组留在设备上。
     *
     * 单行局部模式含 w 项时，稠密分解和回代分别需要 O(w³) 和 O(w²) 的标量运算。
     * w 受行宽上限约束，所有行共用同一种有界的 warp 暂存布局。
     *
     * @par 计量与失败处理
     * 本次调用累计扣除逆对角、状态字、计数与偏移、因子与转置两组条目、扫描及转置暂存。
     * 临时数组在函数退出时释放。预算余额记录累计扣减，异常退出时可能已修改。
     * 若调用方需要失败后保留原预算，应传入独立的候选余额。
     * 输入快照、后续 SpMV 资源及库隐藏分配由各自的持有者另行处理。
     *
     * @tparam T 实数精度，支持 float 和 double。局部分解和回代以 double 计算。
     * @tparam I 输入 CSR 的有符号 32 位或 64 位索引类型。
     * @param[in] matrix 非空对称正定方阵的规范设备 CSR，行内列号严格递增，系数有限。
     * @param[in] width 因子每行允许的最大项数，含对角，范围为 1 至 operators::fsai::maxRowEntries。
     * @param[in,out] remaining 候选设备分配中可用于本段流程的剩余字节数。
     * @pre 当前设备与 matrix 一致，输入在调用前已就绪。全局正定性由调用方保证。
     * @return 两份独立拥有设备存储的 32 位 CSR，first 为 G，second 为 Gᵀ。
     * @throws std::length_error 行数加一或因子项数上界超出 32 位范围，或显式分配超出预算。
     * @throws std::invalid_argument 对角或其倒数无效、条目不对称、局部主元或因子系数无效，或输出 CSR 校验失败。
     * @throws CudaError 设备分配、启动、扫描、同步或回读失败。
     * @throws std::runtime_error cuSPARSE 资源或转置操作失败。
     *
     * @see emberfield::kernels::fsai::buildFactor
     * @see emberfield::algorithms::fsai::apply
     */
    template <linalg::Scalar T, CsrIndex I>
    std::pair<CsrMatrix<T, int>, CsrMatrix<T, int>> buildFactors(const CsrMatrix<T, I>& matrix, int width,
                                                                 std::size_t& remaining) {
        EMBERFIELD_NVTX_SCOPE("emberfield::Fsai::buildFactors");
        const auto n = matrix.rowCount();
        if (!std::in_range<int>(n + 1) ||
            !std::in_range<int>(std::min(matrix.nonZeroCount(), emberfield::detail::checkedProduct(n, width)))) {
            throw std::length_error("FSAI factor exceeds 32-bit transpose capacity");
        }
        const int rows = static_cast<int>(n);
        const auto* offsets = matrix.rowOffsets().deviceData();
        const auto* columns = matrix.columnIndices().deviceData();
        const auto* values = matrix.deviceValues();
        constexpr bool wide = sizeof(I) == 8;

        reserve(remaining, n, sizeof(T));
        reserve(remaining, n + 1, 3 * sizeof(int));
        reserve(remaining, 1, sizeof(int));
        CudaBuffer<T> inverse(n);
        CudaBuffer<int> status(1);
        local::positiveDiagonal(n, offsets, columns, values, wide, inverse.deviceData(), status.deviceData());
        operators::local::symmetryKernel(n, offsets, columns, values, wide, status.deviceData());
        if (local::local_detail::read(status.deviceData())) {
            throw std::invalid_argument("FSAI requires a symmetric matrix");
        }

        CudaBuffer<int> counts(n + 1), factorOffsets(n + 1);
        operators::fsai::count(rows, width, offsets, columns, values, wide, counts.deviceData());
        std::size_t bytes{};
        execution::check(operators::reduction::exclusiveSum(nullptr, bytes, counts.deviceData(),
                                                            factorOffsets.deviceData(), rows + 1),
                         "FSAI scan size");
        reserve(remaining, bytes, 1);
        CudaBuffer<std::byte> scan(bytes);
        execution::check(operators::reduction::exclusiveSum(scan.deviceData(), bytes, counts.deviceData(),
                                                            factorOffsets.deviceData(), rows + 1),
                         "FSAI scan");
        const int nnz = local::local_detail::read(factorOffsets.deviceData() + n);
        reserve(remaining, nnz, 2 * (sizeof(int) + sizeof(T)));
        CudaBuffer<int> factorColumns(nnz);
        CudaBuffer<T> factorValues(nnz);
        operators::fsai::build(rows, offsets, columns, values, inverse.deviceData(), wide, factorOffsets.deviceData(),
                               factorColumns.deviceData(), factorValues.deviceData(), status.deviceData());
        if (local::local_detail::read(status.deviceData())) {
            throw std::invalid_argument("FSAI local factorization has a nonpositive pivot or invalid coefficient");
        }
        auto factor = makeDeviceCsr(n, n, std::move(factorOffsets), std::move(factorColumns), std::move(factorValues));
        auto transposed = operators::fsai::transpose(factor, remaining);
        return {std::move(factor), std::move(transposed)};
    }

    /*!
     * @brief 用两份已准备的稀疏乘法资源覆盖预条件校正。
     *
     * @details 先计算 intermediate = G rhs，第一次 SpMV 完成后，再计算 result = Gᵀ intermediate。
     * 第二次 SpMV 开始时原右端已经消费完毕，因此 rhs 与 result 可以指向同一向量。
     * 两次调用均复用描述符与工作区，按各自的执行流同步。函数返回时输出可供后续计算使用。
     *
     * @tparam T 因子和向量的实数精度，支持 float 和 double。
     * @param[in] factor 绑定 G 的乘法视图，借用其中可重绑的描述符与暂存。
     * @param[in] transposed 绑定同一 G 的显式转置的乘法视图，借用另一份描述符与暂存。
     * @param[in] rhs 待校正的向量，长度等于因子阶数。
     * @param[out] intermediate 独立设备向量，接收 G rhs。
     * @param[out] result 接收最终校正的设备向量，原值无需初始化。
     * @pre 两份因子与三个向量同设备，向量均为 Global 存储且输入已就绪。
     * @pre intermediate 与其余两向量不交叠。持有者在调用期间保持视图有效并串行使用其描述符。
     * @throws std::invalid_argument 任一次 SpMV 的尺寸、设备、存储方式或同次乘法输入输出别名校验失败。
     * @throws std::runtime_error 描述符重绑、SpMV 提交或流同步失败。
     * @throws CudaError 设置当前设备失败。
     * @note 第二次乘法失败时，中间乘积可能已写入，输出可能包含部分结果。
     *
     * @par 使用示例
     * forward 和 backward 分别持有 G 及 Gᵀ 的乘法资源。workspace 与输入输出同设备、等阶且独立。
     * @code{.cpp}
     * emberfield::algorithms::fsai::apply(forward.view(), backward.view(), rhs, workspace, correction);
     * emberfield::algorithms::fsai::apply(forward.view(), backward.view(), nextRhs, workspace, nextCorrection);
     * @endcode
     */
    template <linalg::Scalar T>
    void apply(execution::SparseView<T, int> factor, execution::SparseView<T, int> transposed, const Vector<T>& rhs,
               Vector<T>& intermediate, Vector<T>& result) {
        operators::multiply(factor, rhs, intermediate);
        operators::multiply(transposed, intermediate, result);
    }
} // namespace emberfield::algorithms::fsai
