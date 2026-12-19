/**
 * @file include/Backend/Solver/Preconditioner/BlockCholesky.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 Cholesky 预条件子。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Preconditioner/Options.cuh>
#include <Backend/Solver/Shared/LocalBlockPreconditioner.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockCholesky
     * @brief 用各块的 Cholesky 因子生成预条件校正。
     *
     * @details 准备阶段分别分解连续行列区间对应的主子矩阵，并保存局部下三角因子。
     * 应用阶段先用该因子前代，再用其转置回代。各块并行求解，块外条目不进入局部方程。
     * 准备工作随分块大小增加，局部因子占用按各块阶数平方累加的存储。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR 方阵。规范化后要求正对角、有限倒数及数值对称性。各块的分解必须得到正且有限的主元。用于
     * PCG 时，全局矩阵及完整预条件动作的对称正定性由调用方保证。
     * 自动分块允许最后一块缩短。显式分界须严格递增，从零覆盖至矩阵阶数，各块长度为 1 至 128。
     *
     * @par 准备、应用与复用
     * setup() 在矩阵设备建立规范 CSR 快照，提取块内结构，准备局部计划和校正缓冲区。
     * apply() 暂存右端并计算各块校正，输出向量只需预先分配，初值由组件内部建立。
     * 准备成功后可释放原矩阵。矩阵结构或系数变化后须重新 setup()。
     *
     * @par 前后平滑
     * 工厂分别选择前平滑和后平滑组件，空工厂或零调用次数跳过对应阶段。
     * 前平滑从零开始，此时块内动作校正的是前平滑后的完整系统残差。
     * 后平滑沿用当前校正和原右端。setup() 准备所选组件，工厂及平滑工作区另行计量。
     *
     * @par 所有权与失败边界
     * 实例独占与本次准备相关的执行计划和可写工作区，可移动。准备失败保留最近成功的状态。
     * apply() 要求右端及输出与矩阵同阶同设备，允许别名。内部计算完成后才开始写回，
     * 运算异常可能改变内部缓冲区。调用前须结束冲突的外部异步访问，同一实例上的操作须串行。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型，默认为 int。
     * @see emberfield::iteration::LocalBlockPreconditioner::setup
     * @see emberfield::iteration::LocalBlockPreconditioner::apply
     *
     * @par 使用示例
     * 矩阵为四阶且两个主子块均满足分解条件。两组同设备右端依次复用同一份因子。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/BlockCholesky.cuh>
     *
     * void applyBlockCholeskyToTwoInputs(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& firstRhs, const emberfield::Vector<double>& secondRhs,
     *     emberfield::Vector<double>& firstCorrection, emberfield::Vector<double>& secondCorrection) {
     *     emberfield::BlockCholeskyPreOptions options;
     *     options.blockOffsets_ = {0, 2, 4};
     *     emberfield::BlockCholesky<double> action(options);
     *     action.setup(matrix);
     *     action.apply(firstRhs, firstCorrection);
     *     action.apply(secondRhs, secondCorrection);
     *     // 两个输出分别保存对应右端的局部校正。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockCholesky final : public iteration::LocalBlockPreconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑配置。

        /*!
         * @brief 保存并校验预条件主体校正配置。
         *
         * @details 按 BlockCholeskyPreOptions 设置自动块长或显式行分界及设备预算。块内求解由准备好的因子确定。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、候选设备预算和主体校正配置。
         * @param[in] factories 独立的前后平滑工厂和调用次数，空工厂对应恒等平滑。
         * @throws std::invalid_argument 块长超出 1 至 128、显式分界与非默认块长同时配置，或设备预算为零。
         */
        explicit BlockCholesky(BlockCholeskyPreOptions options = {}, SmootherFactories factories = {}) :
            iteration::LocalBlockPreconditioner<T, I>({LocalRelaxation::Cholesky, T(1), 1, options.blockSize_,
                                                       std::move(options.blockOffsets_), options.maxDeviceBytes_},
                                                      std::move(factories)) {}
    };
} // namespace emberfield
