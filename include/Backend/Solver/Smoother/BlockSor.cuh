/**
 * @file include/Backend/Solver/Smoother/BlockSor.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 SOR 平滑器。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Shared/LocalBlockSmoother.cuh>
#include <Backend/Solver/Smoother/Options.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockSorSmoother
     * @brief 以单向分块 SOR 校正逐轮更新已有近似解。
     *
     * @details 每轮先用完整矩阵计算残差，再将各连续行块的残差交给对应主子矩阵上的 SOR 扫描。
     * 块内扫描从零校正开始，按 backward_ 决定行序并使用最近更新的分量。
     * localSweeps_ 固定局部扫描次数，outerSweeps_ 固定完整残差重算和更新的次数。
     * omega_ 用于块内更新，damping_ 在各块返回后缩放整轮校正。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR
     * 方阵。规范化后的对角须非零且倒数有限。用于上层循环的平滑阶段时，调用方负责判断单向校正和外层方法是否适配。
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
     * 调用方提供有效矩阵、同设备右端和已初始化的近似解。每次调用执行三轮外层校正，各块每轮反向扫描两次。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/BlockSor.cuh>
     *
     * void smoothWithBackwardBlockSor(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::BlockSorSmrOptions<double> options;
     *     options.backward_ = true;
     *     options.localSweeps_ = 2;
     *     options.outerSweeps_ = 3;
     *     options.damping_ = 0.8;
     *     emberfield::BlockSorSmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     // x 保存从调用方初值出发得到的近似解。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockSorSmoother final : public iteration::LocalBlockSmoother<T, I> {
    public:
        /*!
         * @brief 保存并校验平滑配置。
         *
         * @details 按 BlockSorSmrOptions 设置方向、权重、内外轮数和阻尼。默认正向扫描一次，执行一轮外层校正。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、局部动作和外层残差校正配置。
         * @throws std::invalid_argument 扫描或校正次数小于 1、权重或阻尼非法，或分块和预算设置不满足约束。
         */
        explicit BlockSorSmoother(BlockSorSmrOptions<T> options = {}) :
            iteration::LocalBlockSmoother<T, I>(
                {options.backward_ ? LocalRelaxation::BackwardSor : LocalRelaxation::ForwardSor, options.omega_,
                 options.localSweeps_, options.blockSize_, std::move(options.blockOffsets_), options.maxDeviceBytes_},
                options.outerSweeps_, options.damping_) {}
    };
} // namespace emberfield
