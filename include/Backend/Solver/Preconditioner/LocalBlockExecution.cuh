/**
 * @file include/Backend/Solver/Preconditioner/LocalBlockExecution.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 持有 GPU 局部块动作的矩阵数据和可写工作区。
 *
 * @details 构造阶段按给定块边界与预算建立局部数据，Core
 * 完成提取、扫描和可选因子分解。调用阶段复制输入、执行局部动作、核查设备状态，再提交输出。
 *
 * 设备状态与工作向量可以顺序复用。对角动作也复用 Core 的有限性和设备运算契约。
 */
/**
 * @namespace emberfield::preconditioner
 * @brief 提供可替换的预条件组件和局部块动作。
 */

#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Core/Algorithms/Solver/LocalBlock.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <memory>

/**
 * @brief 预条件模块共享的内部设备运算；所有实例仅允许串行调用。
 */
namespace emberfield::preconditioner::detail {

    /**
     * @class emberfield::preconditioner::detail::LocalBlockExecution
     * @brief 持有块内矩阵和固定局部动作的设备资源。
     *
     * @details
     * 构造在所属设备检查预算和块划分，准备块内 CSR、逆对角及可选分解因子。Core
     * 在借入工作区上执行局部提取和计算，状态由此对象管理。
     *
     * apply
     * 允许同一外部向量用于输入和输出，因为先保存内部右端；有限性检查后再向调用方提交。更换矩阵或配置时构造新实例，同一实例的计算须串行。
     *
     * @tparam T 实数精度。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * LocalBlockExecution<double> action(n, nnz, offsets, columns, values, false, blocks, BlockAction::Ssor, 1.0, 1,
     *                                    budget);
     * action.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T>
    class LocalBlockExecution {
    public:
        /*!
         * @brief 校验并建立局部CSR及可选Cholesky因子。
         * @param[in] rows 阶数。
         * @param[in] nonzeros 全矩阵非零数。
         * @param[in] offsets 规范CSR偏移。
         * @param[in] columns 规范CSR列号。
         * @param[in] values 有限数值。
         * @param[in] wide 输入是否64位索引。
         * @param[in] blocks 严格覆盖全部行的分界。
         * @param[in] action 固定动作。
         * @param[in] omega 松弛因子。
         * @param[in] sweeps SOR扫描数。
         * @param[in] budget 候选持久及显式临时设备字节预算，包含来源快照估计。
         * @pre 当前设备正确，输入规范且只读，块大小1..128。
         * @note 无返回值。
         * @code{.cpp}
         * LocalBlockExecution<double> plan(n, nz, rp, ci, av, false, b, BlockAction::Ssor, 1., 1, limit);
         * @endcode
         */
        LocalBlockExecution(std::size_t rows, std::size_t nonzeros, const void* offsets, const void* columns,
                            const T* values, bool wide, std::span<const std::size_t> blocks, BlockAction action,
                            T omega, int sweeps, std::size_t budget) {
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
         * @brief RAII释放，无参数无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * {
         *     LocalBlockExecution<double> plan(n, nz, rp, ci, av, false, b, action, 1., 1, budget);
         * }
         * @endcode
         */
        ~LocalBlockExecution() = default;
        LocalBlockExecution(const LocalBlockExecution&) = delete; //!< 独占工作区，禁止复制。
        LocalBlockExecution& operator=(const LocalBlockExecution&) = delete; //!< 禁止复制赋值。
        /*!
         * @brief 从零计算局部动作，支持所有向量存储和别名。
         * @param[in] rhs 有限输入。
         * @param[in] x 覆盖输出。
         * @pre 维度设备匹配，无并发访问。
         * @note 无返回值；内部错误不提交输出，最终复制失败仅基本保证。
         * @code{.cpp}
         * plan.apply(rhs, z);
         * @endcode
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
        algorithms::local::LocalBlockWorkspace<T> workspace_;
    };

    using algorithms::local::applyDiagonal;
    using algorithms::local::positiveDiagonal;

} // namespace emberfield::preconditioner::detail
