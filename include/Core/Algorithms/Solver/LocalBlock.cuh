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
         * @brief 检查CUDA调用。
         * @param[in] s 状态。
         * @pre 无。
         * @note 无返回值。
         * @code
         * check(cudaGetLastError());
         * @endcode
         */
        inline void check(cudaError_t s) {
            if (s != cudaSuccess) {
                throw CudaError(s, "Local block execution");
            }
        }


        /*!
         * @brief 清除复用状态。
         *
         * @param[in] p 状态。
         *
         * @pre 当前设备正确。
         *
         * @note 无返回值。
         *
         * @code
         * reset(status);
         * @endcode
         */
        inline void reset(int* p) { check(cudaMemset(p, 0, sizeof(int))); }
        /*!
         * @brief 同步并读取状态。
         * @param[in] p 状态。
         * @pre 当前设备正确。
         * @return 状态值。
         * @code
         * auto s=read(status);
         * @endcode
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
     * @brief 保存局部块提取、因子和应用缓冲。
     *
     * @details
     * 边界与局部 CSR 用全宽位置组织，行数、块数、动作和参数由 Backend 在准备前写入。分块 Cholesky
     * 另外使用因子偏移和连续因子存储， 其他动作可只依赖逆对角和局部 CSR。
     *
     * 输入副本、局部解、辅助量及设备状态可在多次调用间复用。工作区由其持有者管理，写入例程须串行，准备失败时调用方丢弃候选。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * prepareLocalBlocks(workspace, n, nnz, rp, ci, av, wide, boundaries, budget);
     * @endcode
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
     * @brief 在调用方的工作区建立局部块预条件数据。
     *
     * @details
     * 按连续块边界检查对角与必要的对称性，统计块内非零并扫描得到局部行偏移，再填入列和值。采用 Cholesky
     * 时另分配分块因子，检查分解后的主元状态。
     *
     * 预算检查覆盖来源 CSR 的估算空间、局部 CSR、状态和显式临时区。准备失败可留下部分构建的工作区，Backend
     * 应丢弃尚未发布的候选，不把它交给 applyLocalBlocks。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in,out] s 具有动作、块数和扫掠选项的可写候选工作区。
     * @param[in] n 行数。
     * @param[in] nz 输入 CSR 非零数。
     * @param[in] rp 设备端行偏移。
     * @param[in] ci 设备端列索引。
     * @param[in] av 设备端数值。
     * @param[in] wide 结构索引为 64 位时为 true。
     * @param[in] boundaries 完整连续块边界。
     * @param[in] budget 允许使用的字节预算。
     * @pre 矩阵是当前设备上的规范非空方阵，块边界与工作区配置一致。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 对角、对称性或分解检查失败。
     * @throws std::length_error 工作规模超过设备接口或预算。
     * @throws CudaError 设备操作失败。
     *
     * @code{.cpp}
     * prepareLocalBlocks(workspace, n, nnz, rowOffsets, columns, values, wide, boundaries, budget);
     * @endcode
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
     * @brief 用已准备的块数据执行独立局部近似求解。
     *
     * @details
     * 清空设备状态，再按动作选择局部松弛或因子求解。每块仅访问块内的局部
     * CSR，结果写入工作区解，有些动作会更新辅助向量。每次调用由 rhs 重新得到块解。
     *
     * 调用同步读取状态以检查结果有限性。算法本身不给外部目标写入；Backend 可在本函数返回后把内部解提交给调用方。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in,out] s 已成功准备、含解和辅助向量的设备工作区。
     * @param[in] rhs 与工作区等长且同设备的只读输入。
     * @pre 调用者独占工作区，设备已选择且输入不与解和辅助向量重叠。
     * @note 本函数无返回值。
     * @throws std::runtime_error 局部结果或输入出现非有限值。
     * @throws CudaError CUDA 运行失败。
     *
     * @code{.cpp}
     * applyLocalBlocks(workspace, rhs);
     * @endcode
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
