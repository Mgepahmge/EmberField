/**
 * @file include/Backend/Solver/Preconditioner/BlockSor.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 SOR 预条件子。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Preconditioner/Options.cuh>
#include <Backend/Solver/Shared/LocalBlockPreconditioner.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockSor
     * @brief 用固定次数的单向分块 SOR 扫描生成预条件校正。
     *
     * @details 每个块取原矩阵连续行列区间对应的主子矩阵。应用时各块的校正从零开始，并行处理。
     * 块内按配置方向逐行扫描，当前行使用同一块内最近更新的分量。
     * omega_ 控制本行新旧值的混合，localSweeps_ 决定扫描次数，应用阶段按固定次数结束。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR 方阵。规范化后的对角须非零且倒数有限。单向扫描通常产生非对称预条件动作，适合搭配
     * BiCGStab 等允许非对称预条件子的求解器。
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
     * 调用方已在矩阵设备上准备 rhs 和初始解 x。求解器接管预条件子，并在 setup() 中完成绑定。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/BiCgStab.cuh>
     * #include <Backend/Solver/Preconditioner/BlockSor.cuh>
     * #include <memory>
     * #include <utility>
     *
     * auto solveWithBlockSor(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::BlockSorPreOptions<double> options;
     *     options.backward_ = true;
     *     options.localSweeps_ = 2;
     *     options.omega_ = 0.9;
     *     options.blockSize_ = 16;
     *     auto preconditioner = std::make_unique<emberfield::BlockSor<double>>(options);
     *     emberfield::BiCgStab<double> solver({}, std::move(preconditioner));
     *     solver.setup(matrix);
     *     // 调用方根据返回的 status_ 判断是否收敛。
     *     return solver.apply(rhs, x);
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockSor final : public iteration::LocalBlockPreconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑配置。

        /*!
         * @brief 保存并校验预条件主体校正配置。
         *
         * @details 按 BlockSorPreOptions 选择扫描方向、权重、块内扫描次数及分块方式。默认正向扫描一次，权重为 1。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、候选设备预算和主体校正配置。
         * @param[in] factories 独立的前后平滑工厂和调用次数，空工厂对应恒等平滑。
         * @throws std::invalid_argument 扫描次数小于 1、权重非有限或超出 (0, 2)，或分块和预算设置非法。
         */
        explicit BlockSor(BlockSorPreOptions<T> options = {}, SmootherFactories factories = {}) :
            iteration::LocalBlockPreconditioner<T, I>(
                {options.backward_ ? LocalRelaxation::BackwardSor : LocalRelaxation::ForwardSor, options.omega_,
                 options.localSweeps_, options.blockSize_, std::move(options.blockOffsets_), options.maxDeviceBytes_},
                std::move(factories)) {}
    };
} // namespace emberfield
