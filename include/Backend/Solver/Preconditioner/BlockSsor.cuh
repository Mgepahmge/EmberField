/**
 * @file include/Backend/Solver/Preconditioner/BlockSsor.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 SSOR 预条件子。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Preconditioner/Options.cuh>
#include <Backend/Solver/Shared/LocalBlockPreconditioner.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockSsor
     * @brief 用分块 SSOR 的对称局部动作生成预条件校正。
     *
     * @details 每个块独立提取连续行列区间内的主子矩阵。将块矩阵写成 D + L + U 后，
     * 应用阶段依次用 D + omega*L 做前代、乘 D、用 D + omega*U 做回代，
     * 再以 omega*(2-omega) 缩放结果。每次应用使用同一个权重和固定的三角求解顺序。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR 方阵。规范化后要求正对角、有限倒数及数值对称性。用于 PCG
     * 时，调用方须保证全局矩阵和包含前后平滑在内的预条件动作均满足对称正定要求。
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
     * 矩阵满足上述 SSOR 条件，rhs 与 correction 在矩阵设备上分配。该示例配置一次带权 Jacobi 后平滑。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/BlockSsor.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     * #include <memory>
     * #include <utility>
     *
     * void applyBlockSsorWithPostSmoothing(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& correction) {
     *     emberfield::BlockSsorPreOptions<double> options;
     *     options.omega_ = 1.2;
     *     emberfield::BlockSsor<double>::SmootherFactories factories;
     *     factories.post_ = [] {
     *         return std::make_unique<emberfield::Jacobi<double>>(emberfield::JacobiSmrOptions<double>{1, 0.75});
     *     };
     *     emberfield::BlockSsor<double> action(options, std::move(factories));
     *     action.setup(matrix);
     *     action.apply(rhs, correction);
     *     // correction 包含局部 SSOR 校正及随后的 Jacobi 更新。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockSsor final : public iteration::LocalBlockPreconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑配置。

        /*!
         * @brief 保存并校验预条件主体校正配置。
         *
         * @details 按 BlockSsorPreOptions 设置分块、松弛权重及候选设备预算。默认权重为 1。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、候选设备预算和主体校正配置。
         * @param[in] factories 独立的前后平滑工厂和调用次数，空工厂对应恒等平滑。
         * @throws std::invalid_argument 权重非有限或超出 (0, 2)，或分块和预算设置非法。
         */
        explicit BlockSsor(BlockSsorPreOptions<T> options = {}, SmootherFactories factories = {}) :
            iteration::LocalBlockPreconditioner<T, I>({LocalRelaxation::Ssor, options.omega_, 1, options.blockSize_,
                                                       std::move(options.blockOffsets_), options.maxDeviceBytes_},
                                                      std::move(factories)) {}
    };
} // namespace emberfield
