/**
 * @file include/Backend/Solver/Smoother/BlockSsor.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 SSOR 平滑器。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Shared/LocalBlockSmoother.cuh>
#include <Backend/Solver/Smoother/Options.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockSsorSmoother
     * @brief 以分块 SSOR 校正平滑完整系统的残差。
     *
     * @details 每轮从当前近似解重算完整残差，块外耦合通过残差参与更新。
     * 各块对相应残差分别做带权前代和回代，中间乘对角，最后乘 omega*(2-omega)。
     * 每轮把 damping_ 乘局部校正累加到近似解。outerSweeps_ 决定完整残差重算次数。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR 方阵。规范化后要求各行具有正对角和有限倒数，且矩阵通过数值对称性检查。用作 AMG
     * 平滑器时，每个由工厂建立的实例均需在对应层矩阵上满足这些条件。
     * 自动分块允许最后一块缩短。显式分界须严格递增，从零覆盖至矩阵阶数，各块长度为 1 至 128。
     *
     * @par 准备、应用与复用
     * setup() 在矩阵设备建立规范 CSR 快照、完整矩阵的乘法计划和局部校正计划。
     * 两个计划共用快照。工作向量分别保存右端、当前近似解、残差和局部校正。
     * apply() 暂存 rhs 和已初始化的 x，逐轮重算残差并更新解。再次调用可沿用上次结果。
     * 准备成功后可释放原矩阵。矩阵结构或系数变化后须重新 setup()。
     *
     * @par 所有权与失败边界
     * 实例独占与本次准备相关的执行计划和可写工作区，可移动。准备失败保留最近成功的状态。
     * apply() 要求右端及输出与矩阵同阶同设备，允许别名。内部计算完成后才开始写回，
     * 运算异常可能改变内部缓冲区。调用前须结束冲突的外部异步访问，同一实例上的操作须串行。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型，默认为 int。
     * @see emberfield::iteration::LocalBlockSmoother::setup
     * @see emberfield::iteration::LocalBlockSmoother::apply
     *
     * @par 使用示例
     * 本例假定 AMG 各使用该平滑器的层矩阵均满足其数值要求。工厂按值捕获配置，每次调用生成独立的平滑器。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Amg.cuh>
     * #include <Backend/Solver/Smoother/BlockSsor.cuh>
     * #include <memory>
     * #include <utility>
     *
     * void applyAmgWithBlockSsor(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& correction) {
     *     emberfield::BlockSsorSmrOptions<double> options;
     *     options.blockSize_ = 16;
     *     options.outerSweeps_ = 2;
     *     emberfield::Amg<double>::SmootherFactories factories;
     *     factories.pre_ = [options] {
     *         return std::make_unique<emberfield::BlockSsorSmoother<double>>(options);
     *     };
     *     factories.post_ = factories.pre_;
     *     emberfield::Amg<double> action({}, std::move(factories));
     *     action.setup(matrix);
     *     action.apply(rhs, correction);
     *     // correction 保存采用分块 SSOR 前后平滑的 AMG 校正。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockSsorSmoother final : public iteration::LocalBlockSmoother<T, I> {
    public:
        /*!
         * @brief 保存并校验平滑配置。
         *
         * @details 按 BlockSsorSmrOptions 设置松弛权重、外层轮数、阻尼及候选设备预算。每轮固定完成一次 SSOR 动作。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、局部动作和外层残差校正配置。
         * @throws std::invalid_argument 权重不在 (0, 2) 内、外层轮数小于 1、阻尼非有限或非正，或分块和预算设置非法。
         */
        explicit BlockSsorSmoother(BlockSsorSmrOptions<T> options = {}) :
            iteration::LocalBlockSmoother<T, I>({LocalRelaxation::Ssor, options.omega_, 1, options.blockSize_,
                                                 std::move(options.blockOffsets_), options.maxDeviceBytes_},
                                                options.outerSweeps_, options.damping_) {}
    };
} // namespace emberfield
