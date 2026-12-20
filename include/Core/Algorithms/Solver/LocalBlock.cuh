/**
 * @file include/Core/Algorithms/Solver/LocalBlock.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备并执行设备上的局部块预条件动作。
 *
 * @details 准备阶段在预算内提取块内稀疏结构、检查对角和必要的对称性，并按选择构造 Cholesky
 * 因子。应用阶段用调用方拥有的工作区执行局部扫描或分解求解， 汇总失败状态。
 */
#pragma once
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Reduction/Primitives.cuh>
#include <Core/Operators/Sparse/LocalBlock.cuh>
#include <limits>
#include <span>
#include <vector>

namespace emberfield::algorithms::local {
    using preconditioner::detail::BlockAction;

    namespace local_detail {
        /*!
         * @brief 检查 CUDA 调用状态。
         * @param[in] s 运行时返回的 CUDA 状态。
         * @throws CudaError 状态不是 cudaSuccess。
         */
        inline void check(cudaError_t s) {
            if (s != cudaSuccess) {
                throw CudaError(s, "Local block execution");
            }
        }

        /*!
         * @brief 将借用的设备错误标志清零。
         * @param[out] p 当前设备上可写的单个状态字。
         * @throws CudaError CUDA 清零调用失败。
         */
        inline void reset(int* p) { check(cudaMemset(p, 0, sizeof(int))); }

        /*!
         * @brief 检查最近的启动状态并回读设备错误标志。
         * @param[in] p 当前设备上的单个状态字。
         * @return 同步传输得到的主机状态值。
         * @throws CudaError 启动检查或状态回读失败。
         */
        inline int read(const int* p) {
            check(cudaGetLastError());
            int s{};
            check(cudaMemcpy(&s, p, sizeof(s), cudaMemcpyDeviceToHost));
            return s;
        }


    } // namespace local_detail

    /*!
     * @brief 提取正对角的有限倒数。
     *
     * @details
     * 清空复用的错误标志，按行查找规范矩阵的对角并检查倒数。核函数对失败行设置状态，返回前读取状态并报告异常。
     *
     * 只有整体无错误时 inverse 才能用作对角预条件。该入口复用调用方提供的状态和输出缓冲，矩阵和临时存储均由调用方持有。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in] n 非空方阵的阶数。
     * @param[in] rp 设备 CSR 行偏移。
     * @param[in] ci 设备 CSR 列索引。
     * @param[in] av 设备 CSR 系数。
     * @param[in] wide 结构使用 64 位索引。
     * @param[out] inverse 可写的 n 个设备倒数。
     * @param[out] status 单个可写设备状态。
     * @pre 当前设备、CSR 规范结构及指针有效性由调用方保证。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 对角不满足正、有限或倒数可表示。
     * @throws CudaError 设备失败。
     *
     * @code{.cpp}
     * positiveDiagonal(n, rp, ci, av, wide, inverse, status);
     * @endcode
     */
    template <linalg::Scalar T>
    void positiveDiagonal(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inverse,
                          int* status) {
        local_detail::reset(status);
        operators::local::diagonalKernel(n, rp, ci, av, wide, inverse, true, status);
        if (local_detail::read(status)) {
            throw std::invalid_argument("Preconditioner requires positive finite diagonal and reciprocal");
        }
    }

    /*!
     * @brief 使用预先计算的对角倒数缩放设备右端项。
     *
     * @details 每个分量使用同一位置的倒数与右端相乘。该入口复用调用方分配的输出和状态字，在内核执行前重置状态，
     * 完成后回读并检查非有限输入或结果。预条件子适配层负责在接受输出前处理异常。
     *
     * 该操作只访问设备数组，不能在入口根据裸指针推断长度。状态异常时结果可能已部分写入，调用方应丢弃候选。
     *
     * @tparam T 设备数组的实数精度。
     * @param[in] n 处理的分量数。
     * @param[in] inverse 长度至少为 n 的设备对角倒数数组。
     * @param[in] rhs 长度至少为 n 的设备右端。
     * @param[out] result 长度至少为 n 的可写设备结果。
     * @param[in,out] status 可重用的一个设备状态字，由入口负责清零。
     * @pre 当前设备与这些缓冲区一致，异步访问已经安排妥当。
     * @throws std::runtime_error 输入或缩放结果非有限。
     * @throws CudaError 设备状态操作失败。
     *
     * @code{.cpp}
     * applyDiagonal(size, inverse, rhs, result, status);
     * @endcode
     */
    template <linalg::Scalar T>
    void applyDiagonal(std::size_t n, const T* inverse, const T* rhs, T* result, int* status) {
        local_detail::reset(status);
        operators::local::scaleKernel(n, inverse, rhs, result, status);
        if (local_detail::read(status)) {
            throw std::runtime_error("Nonfinite diagonal preconditioner input or result");
        }
    }

    /**
     * @struct emberfield::algorithms::local::LocalBlockWorkspace
     * @brief 持有局部块提取、分解及重复应用所需的设备存储。
     *
     * @details
     * 连续块边界将全局自由度划分成互不交叠的局部子区间。offsets_ 按全局行号组织块内 CSR 的行偏移，columns_
     * 存储相应块内的局部列号，values_ 保存块内系数。各行的逆对角由 inverse_ 保存，为松弛计算提供逐行缩放。Cholesky
     * 动作还需要 factorOffsets_ 与 factor_，各块的稠密因子按块行数的平方连续分配。
     *
     * 工作区同时保存固定动作、松弛权重和扫描数。rhs_、solution_ 和 auxiliary_
     * 由上层准备，分别用于内部输入、块解和三角求解中间量。status_
     * 在设备检查与应用期间反复清零并回读。工作区通过成员自身的 RAII
     * 语义持有设备资源，算法入口借用该对象进行准备与计算；调用方管理跨调用生命周期。
     *
     * 准备与应用必须使用一致的设备、阶数和块划分。同一工作区的写入须顺序执行。准备失败时可能部分建立存储，应由持有者丢弃失败候选。
     *
     * @tparam T 实数标量类型。
     */
    template <linalg::Scalar T>
    struct LocalBlockWorkspace {
        std::size_t rows_{}, //!< 全局自由度数。
            blocks_{}; //!< 划分所得局部块数。
        int device_{}; //!< 所属设备。
        BlockAction action_{}; //!< 固定局部动作。
        T omega_{}; //!< 固定松弛因子。
        int sweeps_{}; //!< 固定SOR轮数。
        CudaBuffer<std::size_t> boundaries_, //!< 各局部块的行边界。
            offsets_, //!< 局部 CSR 行偏移。
            columns_, //!< 局部 CSR 列索引。
            factorOffsets_; //!< 稠密块在因子存储中的偏移。
        CudaBuffer<T> values_, //!< 局部块的 CSR 数值。
            factor_; //!< 可选 Cholesky 因子。
        CudaBuffer<int> status_; //!< 复用设备状态。
        Vector<T> inverse_, //!< 对应行的逆对角。
            rhs_, //!< 内部右端项缓存。
            solution_, //!< 内部局部解缓存。
            auxiliary_; //!< 执行期间的辅助向量。
    };

    /*!
     * @brief 建立局部块稀疏结构及可选稠密 Cholesky 因子。
     *
     * @details
     * 首先检查行数是否满足设备扫描接口的 int 计数范围，并累计设备内存预算。预算包括来源
     * CSR、块边界、局部行偏移、四个向量、状态字和扫描临时区。随后分配边界、偏移、逆对角和设备状态，检查各行对角存在且倒数有限。SSOR
     * 和 Cholesky 还要求正对角及完整输入矩阵数值对称。
     *
     * 按连续块边界统计各行保留的块内条目数，再执行包含式前缀和得到局部 CSR
     * 偏移。读取末端偏移以确定存储总量，计入预算后分配列号和系数数组，并填充块内条目。列下标采用相对于当前块起点的局部编号。该阶段结束时同步默认流。
     *
     * 若动作是
     * Cholesky，则按每块行数的平方计算稠密因子偏移，检查整数溢出和追加预算，分配设备因子并逐块分解。回读状态检查各块主元是否正且有限。其余动作复用局部
     * CSR 和逆对角。
     *
     * 本入口建立结构及因子，rhs_、solution_、auxiliary_
     * 由调用方另行准备。失败时工作区可能已经部分写入，须由上层处理候选资源。
     *
     * @tparam T 实数标量类型。
     * @param[in,out] s 已设置行数、块数、设备和动作参数的候选工作区。
     * @param[in] n 非空方阵阶数。
     * @param[in] nz 来源 CSR 存储条目数。
     * @param[in] rp 设备端行偏移。
     * @param[in] ci 设备端列索引。
     * @param[in] av 设备端数值。
     * @param[in] wide 使用 64 位结构索引时为 true，否则使用 32 位索引。
     * @param[in] boundaries 主机端连续块边界，首元素为 0，末元素为 n。
     * @param[in] budget 所计入资源的总字节预算。
     * @pre 当前设备正确，矩阵为合法规范 CSR，边界严格递增且长度为块数加一。
     * @throws std::invalid_argument 对角、对称性或局部 Cholesky 主元检查失败。
     * @throws std::length_error 超过扫描范围、预算或尺寸计算范围。
     * @throws CudaError CUDA 操作失败。
     */
    template <linalg::Scalar T>
    void prepareLocalBlocks(LocalBlockWorkspace<T>& s, std::size_t n, std::size_t nz, const void* rp, const void* ci,
                            const T* av, bool wide, std::span<const std::size_t> boundaries, std::size_t budget) {
        const auto action = s.action_;
        // CUB的此处计数接口明确限制int；宽索引仍不窄化，超范围在构建前显式拒绝。
        if (n >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("Local block scan exceeds item limit");
        }
        std::size_t bytes = 0;
        const auto account = [&](std::size_t count, std::size_t item) {
            const auto add = emberfield::detail::checkedProduct(count, item);
            if (add > budget || bytes > budget - add) {
                throw std::length_error("Block preconditioner exceeds device budget");
            }
            bytes += add;
        };
        account(n + 1, wide ? 8 : 4);
        account(nz, (wide ? 8 : 4) + sizeof(T));
        account(boundaries.size(), sizeof(std::size_t));
        account(n + 1, sizeof(std::size_t));
        account(n, sizeof(T) * 4);
        account(1, sizeof(int));
        std::size_t tempBytes{};
        local_detail::check(operators::reduction::inclusiveSum(nullptr, tempBytes, static_cast<std::size_t*>(nullptr),
                                                               static_cast<std::size_t*>(nullptr),
                                                               static_cast<int>(n + 1)));
        account(tempBytes, 1);
        s.boundaries_ = CudaBuffer<std::size_t>(boundaries);
        s.offsets_ = CudaBuffer<std::size_t>(n + 1);
        s.status_ = CudaBuffer<int>(1);
        s.inverse_ = Vector<T>(n);
        local_detail::reset(s.status_.deviceData());
        operators::local::diagonalKernel(n, rp, ci, av, wide, s.inverse_.deviceData(),
                                         action == BlockAction::Ssor || action == BlockAction::Cholesky,
                                         s.status_.deviceData());
        if (local_detail::read(s.status_.deviceData())) {
            throw std::invalid_argument("Missing, zero, nonfinite or incompatible diagonal");
        }
        if (action == BlockAction::Ssor || action == BlockAction::Cholesky) {
            local_detail::reset(s.status_.deviceData());
            operators::local::symmetryKernel(n, rp, ci, av, wide, s.status_.deviceData());
            if (local_detail::read(s.status_.deviceData())) {
                throw std::invalid_argument("Symmetric block action requires numerically symmetric input");
            }
        }
        {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::extract", NvtxColor::Cyan);
            CudaBuffer<unsigned char> temp(tempBytes);
            operators::local::countKernel(s.blocks_, s.boundaries_.deviceData(), rp, ci, wide, s.offsets_.deviceData());
            local_detail::check(cudaGetLastError());
            local_detail::check(operators::reduction::inclusiveSum(temp.deviceData(), tempBytes,
                                                                   s.offsets_.deviceData(), s.offsets_.deviceData(),
                                                                   static_cast<int>(n + 1)));
            std::size_t localNz{};
            local_detail::check(
                cudaMemcpy(&localNz, s.offsets_.deviceData() + n, sizeof(localNz), cudaMemcpyDeviceToHost));
            account(localNz, sizeof(std::size_t) + sizeof(T));
            s.columns_ = CudaBuffer<std::size_t>(localNz);
            s.values_ = CudaBuffer<T>(localNz);
            operators::local::fillKernel(s.blocks_, s.boundaries_.deviceData(), rp, ci, av, wide,
                                         s.offsets_.deviceData(), s.columns_.deviceData(), s.values_.deviceData());
            local_detail::check(cudaGetLastError());
            local_detail::check(cudaStreamSynchronize(nullptr));
        }
        if (action == BlockAction::Cholesky) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::factor", NvtxColor::Magenta);
            std::vector<std::size_t> fp{0};
            for (std::size_t b = 0; b < s.blocks_; ++b) {
                const auto size = boundaries[b + 1] - boundaries[b],
                           count = emberfield::detail::checkedProduct(size, size);
                if (count > std::numeric_limits<std::size_t>::max() - fp.back()) {
                    throw std::length_error("Factor offset overflow");
                }
                fp.push_back(fp.back() + count);
            }
            account(fp.size(), sizeof(std::size_t));
            account(fp.back(), sizeof(T));
            s.factorOffsets_ = CudaBuffer<std::size_t>(fp);
            s.factor_ = CudaBuffer<T>(fp.back());
            local_detail::reset(s.status_.deviceData());
            operators::local::factorKernel(s.blocks_, s.boundaries_.deviceData(), s.factorOffsets_.deviceData(),
                                           s.offsets_.deviceData(), s.columns_.deviceData(), s.values_.deviceData(),
                                           s.factor_.deviceData(), s.status_.deviceData());
            if (local_detail::read(s.status_.deviceData())) {
                throw std::invalid_argument("Local Cholesky has nonpositive or nonfinite pivot");
            }
        }
    }

    /*!
     * @brief 应用已准备的局部块动作，计算独立的块内校正。
     *
     * @details
     * 清零设备状态后提交块内求解。各块从零开始生成局部解，只访问所属自由度的右端和块内系数。单向 SOR
     * 在块内按照行顺序扫描，使用本轮已更新的分量。SSOR 依次执行 D+ωL 的下三角求解、对角缩放、D+ωU 的上三角求解以及
     * ω(2-ω) 缩放。Cholesky 使用准备阶段得到的局部因子完成前代和回代。
     *
     * 不同块相互独立，完整矩阵的块外耦合通过外层残差迭代处理。solution_ 接收局部求解结果，必要时借用 auxiliary_
     * 保存中间量。已构造的局部结构、逆对角及因子可重复使用。
     *
     * 提交计算后回读设备状态，检查输入和结果是否有限。成功后上层可将内部解复制到外部输出。失败时内部解可能部分写入。
     *
     * @tparam T 实数标量类型。
     * @param[in,out] s 已完成准备且具有足够解向量、辅助向量空间的工作区。
     * @param[in] rhs 与矩阵阶数相同的只读设备右端。
     * @pre 调用者独占工作区，当前设备正确，输入与解及辅助向量不交叠。
     * @throws std::runtime_error 输入或局部求解结果出现非有限值。
     * @throws CudaError CUDA 操作失败。
     */
    template <linalg::Scalar T>
    void applyLocalBlocks(LocalBlockWorkspace<T>& s, const Vector<T>& rhs) {

        local_detail::reset(s.status_.deviceData());
        {
            EMBERFIELD_NVTX_SCOPE("emberfield::LocalBlockExecution::localSweep");
            operators::local::solveKernel(s.blocks_, s.boundaries_.deviceData(), s.offsets_.deviceData(),
                                          s.columns_.deviceData(), s.values_.deviceData(), s.inverse_.deviceData(),
                                          s.factorOffsets_.deviceData(), s.factor_.deviceData(), s.action_, s.omega_,
                                          s.sweeps_, rhs.deviceData(), s.solution_.deviceData(),
                                          s.auxiliary_.deviceData(), s.status_.deviceData());
        }
        if (local_detail::read(s.status_.deviceData())) {
            throw std::runtime_error("Nonfinite local preconditioner input or result");
        }
    }
} // namespace emberfield::algorithms::local
