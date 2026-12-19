/**
 * @file include/Backend/Solver/Smoother/BlockCholesky.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供分块 Cholesky 平滑器。
 *
 * @details 此入口固定块内算法，由 Backend 共享组件管理矩阵快照、计划和工作区。
 */
#pragma once
#include <Backend/Solver/Shared/LocalBlockSmoother.cuh>
#include <Backend/Solver/Smoother/Options.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockCholeskySmoother
     * @brief 用已分解的主子矩阵校正完整残差并更新近似解。
     *
     * @details 准备阶段按连续行列区间分解各块的主子矩阵。
     * 每轮平滑先用完整矩阵计算当前残差，再以各块因子进行独立前代和回代，把阻尼乘校正累加到近似解。
     * 块外系数始终参与全局残差计算。各轮及后续调用都复用同一组局部因子，因子存储量随各块阶数平方之和增长。
     *
     * @par 矩阵条件与分块
     * 输入须为有限系数的非空 CSR
     * 方阵。规范化后要求正对角、有限倒数及数值对称性。局部因子须通过正有限主元检查。矩阵变化后重新分解并建立乘法计划。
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
     * 矩阵为四阶且各块可分解。示例指定两个两行块，使用同一初值向量执行两次平滑调用。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/BlockCholesky.cuh>
     *
     * void smoothTwiceWithBlockCholesky(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::BlockCholeskySmrOptions<double> options;
     *     options.blockOffsets_ = {0, 2, 4};
     *     options.damping_ = 0.9;
     *     emberfield::BlockCholeskySmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     smoother.apply(rhs, x);
     *     // 第二次调用沿用第一次写回的近似解并复用局部因子。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockCholeskySmoother final : public iteration::LocalBlockSmoother<T, I> {
    public:
        /*!
         * @brief 保存并校验平滑配置。
         *
         * @details 按 BlockCholeskySmrOptions 设置分块、完整残差校正次数及阻尼。三角求解使用准备阶段得到的因子。
         * 构造时检查与矩阵无关的参数，显式分界的覆盖范围和矩阵数值条件在 setup() 中检查。
         *
         * @param[in] options 分块、局部动作和外层残差校正配置。
         * @throws std::invalid_argument 外层轮数小于 1、阻尼非有限或非正，或分块和预算设置非法。
         */
        explicit BlockCholeskySmoother(BlockCholeskySmrOptions<T> options = {}) :
            iteration::LocalBlockSmoother<T, I>({LocalRelaxation::Cholesky, T(1), 1, options.blockSize_,
                                                 std::move(options.blockOffsets_), options.maxDeviceBytes_},
                                                options.outerSweeps_, options.damping_) {}
    };
} // namespace emberfield
