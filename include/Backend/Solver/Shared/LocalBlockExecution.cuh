/**
 * @file include/Backend/Solver/Shared/LocalBlockExecution.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理 GPU 块内校正的设备数据及工作区。
 *
 * @details 构造固定局部动作，应用阶段负责暂存右端和校验后写回。Core 负责块数据提取及数值计算。
 */

#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Core/Algorithms/Solver/LocalBlock.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <memory>

/**
 * @brief 提供分块平滑和预条件主体共用的内部执行资源。
 */
namespace emberfield::iteration {

    /**
     * @class emberfield::iteration::LocalBlockExecution
     * @brief 在给定设备上准备并复用一个固定的分块校正动作。
     *
     * @details 每块使用连续行列区间对应的主子矩阵。构造借用规范 CSR 及块分界，让 Core
     * 提取块 CSR 和逆对角，按需计算 Cholesky 因子。随后分配右端、校正和辅助向量。
     * 来源数组只借用到构造完成。准备时检查对角、相关的对称性和因子主元。
     * 预算包含输入快照估计、局部结构、工作向量以及显式计量的准备临时空间。
     *
     * @par 应用与生命周期
     * apply() 暂存右端，由 Core 从零计算各块，再根据设备状态确认结果有效后写回。
     * 输出原有分配被复用，输入输出同一向量时以调用开始时的输入为准。
     * 实例独占设备资源，使用同一计划的调用须串行。更换矩阵、边界或动作需创建新实例。
     *
     * @tparam T 局部系数和向量的实数精度。
     *
     * @par 使用示例
     * 调用线程已选择矩阵设备。matrix 为规范 32 位 CSR，正对角并满足 SSOR 的数值对称性约束。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/LocalBlockExecution.cuh>
     * #include <array>
     *
     * void applyTwoBlocks(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     const std::array<std::size_t, 3> blocks{0, 2, 4};
     *     constexpr std::size_t budget = 1 << 20;
     *     emberfield::iteration::LocalBlockExecution<double> plan(
     *         4, matrix.nonZeroCount(), matrix.rowOffsets().deviceData(),
     *         matrix.columnIndices().deviceData(), matrix.deviceValues(),
     *         false, blocks, emberfield::preconditioner::detail::BlockAction::Ssor, 1.0, 1, budget);
     *     plan.apply(rhs, x);
     *     // x 保存四行系统的分块校正。
     * }
     * @endcode
     */
    template <linalg::Scalar T>
    class LocalBlockExecution {
    public:
        /*!
         * @brief 用调用方提供的 CSR 和块分界建立局部求解计划。
         *
         * @details 捕获当前设备和动作元数据。Core 核算预算、校验数值，提取每块保留的条目并按需分解。
         * 准备完成后为后续右端分配三个等阶缓存，构造失败时所获资源随成员析构释放。
         *
         * @param[in] rows 非空方阵的阶数。
         * @param[in] nonzeros 全矩阵存储条目数。
         * @param[in] offsets 长度为 rows + 1 的规范 CSR 设备偏移。
         * @param[in] columns 与系数一一对应的零基设备列索引。
         * @param[in] values 规范 CSR 的有限系数。
         * @param[in] wide 为 true 时按 64 位有符号整数解释偏移和列号，为 false 时按 32 位解释。
         * @param[in] blocks 主机分界表，首尾为 0 和 rows，块长为 1 到 128。
         * @param[in] action 已校验的块内动作。
         * @param[in] omega 局部松弛因子。
         * @param[in] sweeps 单向 SOR 扫描数。
         * @param[in] budget 候选资源中计量的字节上限。
         * @pre 当前设备可访问全部 CSR 指针，调用方已准备有效维度、分界和动作参数。
         * @throws std::invalid_argument 对角、对称性或 Cholesky 主元检查失败。
         * @throws std::length_error 扫描范围、尺寸或预算超限。
         * @throws CudaError CUDA 查询、分配或设备计算失败。
         */
        LocalBlockExecution(std::size_t rows, std::size_t nonzeros, const void* offsets, const void* columns,
                            const T* values, bool wide, std::span<const std::size_t> blocks,
                            preconditioner::detail::BlockAction action, T omega, int sweeps, std::size_t budget) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::setup", NvtxColor::Magenta);
            auto& state = workspace_;
            state.rows_ = rows;
            state.blocks_ = blocks.size() - 1;
            state.action_ = action;
            state.omega_ = omega;
            state.sweeps_ = sweeps;
            algorithms::local::local_detail::check(cudaGetDevice(&state.device_));
            algorithms::local::prepareLocalBlocks(state, rows, nonzeros, offsets, columns, values, wide, blocks,
                                                  budget);
            state.rhs_ = Vector<T>(rows);
            state.solution_ = Vector<T>(rows);
            state.auxiliary_ = Vector<T>(rows);
        }

        /*!
         * @brief 释放此动作关联的设备数据及工作向量。
         */
        ~LocalBlockExecution() = default;
        LocalBlockExecution(const LocalBlockExecution&) = delete; //!< 独占工作区，禁止复制。
        LocalBlockExecution& operator=(const LocalBlockExecution&) = delete; //!< 禁止复制赋值。

        /*!
         * @brief 从零计算当前右端的分块校正并覆盖输出。
         *
         * @details 检查向量后进入所属设备，暂存右端，执行局部动作并读取状态。
         * 数值失败发生在最终复制前，内部工作区可被更新。rhs 和 x 可以引用同一向量。
         *
         * @param[in] rhs 局部校正的输入。
         * @param[out] x 已分配的输出校正，长度和设备与计划相同。
         * @pre 外部冲突访问已完成，对该实例串行调用。
         * @throws std::invalid_argument 长度或设备不匹配。
         * @throws std::runtime_error 输入或局部结果出现非有限值。
         * @throws CudaError 设备切换、传输或设备计算失败。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockExecution::apply", NvtxColor::Magenta);
            auto& s = workspace_;
            iteration::validateVectors(s.rows_, s.device_, rhs, x);
            linalg::detail::OperationScope scope(s.device_);
            s.rhs_.copyDataFrom(rhs);
            algorithms::local::applyLocalBlocks(s, s.rhs_);
            x.copyDataFrom(s.solution_);
        }

    private:
        algorithms::local::LocalBlockWorkspace<T> workspace_; //!< 独占的局部矩阵、因子、设备状态与工作向量。
    };


} // namespace emberfield::iteration
