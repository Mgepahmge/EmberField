/**
 * @file include/Backend/Solver/Shared/LocalBlockPreconditioner.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理分块预条件子共享的准备状态和工作区。
 */
#pragma once
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/LocalRelaxation.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>

namespace emberfield::iteration {
    /**
     * @class emberfield::iteration::LocalBlockPreconditioner
     * @brief 用独立局部块的松弛或三角求解构造块 Jacobi 型校正。
     *
     * @details 块按原矩阵的连续行列区间划分，仅保留行列同属该块的系数。
     * 正向与反向 SOR 从零校正出发，按配置次数沿对应行序扫描。
     * SSOR 使用一组前后扫掠，Cholesky 复用准备阶段生成的下三角因子。
     * 各块独立应用，块内按所选动作的次序更新。更小的块保留的局部耦合范围也更小。
     *
     * @par 矩阵条件与动作选择
     * 输入须为有限系数的非空 CSR 方阵。规范化后，各行须有非零有限对角及有限倒数。
     * SSOR 和 Cholesky 还要求正对角及通过数值对称性检查。
     * Cholesky 进一步检查各局部因子的正有限主元。使用 PCG 时，调用方须保证全局系数矩阵
     * 与预条件动作满足对称正定要求，单向 SOR 一般不具备所需的对称性。
     *
     * @par 准备、应用与复用
     * setup() 在矩阵设备上持有规范快照，提取块内稀疏结构，准备倒数或因子以及执行所需缓冲区。
     * 成功后可释放原矩阵。同系数矩阵的后续右端复用同一状态。矩阵系数或结构改变时重新准备。
     * apply() 暂存输入，独立计算各块的校正，检查后覆盖输出。输入输出可以是同一个向量。
     *
     * @par 所有权与失败边界
     * 实例独占状态，支持移动。重新准备失败保留上次成功的状态，准备期间新旧资源可同时存在。
     * 预算约束块校正候选状态及其计量到的工作内存，外部平滑阶段另行分配。执行失败可能修改内部工作区，同一实例须串行使用。
     *
     * @par 前后平滑
     * SmootherFactories 可分别配置前后阶段并控制调用次数。空工厂采用恒等平滑，
     * 次数为零时跳过对应阶段。启用前平滑时从零开始，再把原校正作用于剩余残差。
     * 后平滑沿用当前校正和原右端。setup 负责准备平滑器，候选失败保留上次成功状态。
     *
     * @tparam T 矩阵与向量的实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型。
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class LocalBlockPreconditioner : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑工厂与调用次数。

    protected:
        /*!
         * @brief 保存分块选项并检查与矩阵无关的约束。
         *
         * @details 构造将选项交给局部资源所有者，检查动作、松弛参数、分块方式及预算。
         * 显式边界能否覆盖矩阵及各块大小在 setup 时检查。
         *
         * @param[in] options 固定局部动作及分块配置。
         * @param[in] factories 前后平滑配置，空工厂对应恒等平滑。
         * @throws std::invalid_argument 动作、松弛权重、扫描数、块大小、分块方式组合或预算无效。
         */
        LocalBlockPreconditioner(LocalRelaxationParameters<T> options, SmootherFactories factories) :
            resources_(std::move(options)), factories_(std::move(factories)) {}

        /*!
         * @brief 释放该实例持有的已准备状态。
         */
        ~LocalBlockPreconditioner() override = default;
        LocalBlockPreconditioner(const LocalBlockPreconditioner&) = delete; //!< 禁止复制可变执行状态。
        LocalBlockPreconditioner& operator=(const LocalBlockPreconditioner&) = delete; //!< 禁止复制赋值。
        /*!
         * @brief 转移最近成功准备的状态。
         * @param[in,out] other 移动来源。转移后应重新准备可用状态。
         */
        LocalBlockPreconditioner(LocalBlockPreconditioner&& other) noexcept = default;
        /*!
         * @brief 以来源状态替换当前状态并释放旧资源。
         * @param[in,out] other 移动来源。
         * @return 当前对象。
         */
        LocalBlockPreconditioner& operator=(LocalBlockPreconditioner&& other) noexcept = default;

    public:
        /*!
         * @brief 为给定 CSR 方阵准备可复用的预条件动作。
         *
         * @details 先核算输入快照所需字节数，再构造规范快照并验证分块边界。随后提取局部结构，
         * 按动作准备倒数和可选 Cholesky 因子，分配向量工作区。各步骤均成功后提交候选。
         *
         * 启用的前后平滑器也在候选阶段完成准备，其工厂和 setup 异常向上传播。
         *
         * @param[in] matrix 准备所依据的 CSR 方阵。
         * @pre 矩阵的外部写入已完成，同一实例上的操作串行进行。
         * @throws std::invalid_argument 矩阵、分块、对角、对称性或局部因子检查失败。
         * @throws std::length_error 尺寸、设备扫描容量或配置预算超限。
         * @throws std::bad_alloc 无法分配主机准备状态。
         * @throws CudaError CUDA 设备操作失败。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockPreconditioner::setup", NvtxColor::Magenta);
            auto stages = iteration::PreconditionerSmoothing<T, I>::prepare(matrix, factories_);
            resources_.setup(matrix);
            stages_ = std::move(stages);
        }

        /*!
         * @brief 将已准备的预条件动作作用到输入向量。
         *
         * @details 在准备设备上复制右端至内部缓冲区，再逐块生成校正。回读状态确认输入与校正有限后才写回。
         * 输入输出同向量时使用原输入的副本。
         *
         * 已配置的前后平滑会与原校正组合。组合完成后才复制到输出。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 接收校正量的已分配向量。
         * @pre 已成功 setup。向量长度等于准备时的矩阵阶数，并在同一设备分配。冲突的外部异步访问已结束。
         * @throws std::logic_error 实例尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws std::runtime_error 输入或局部校正含非有限值。
         * @throws CudaError CUDA 设备操作失败。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockPreconditioner::apply", NvtxColor::Magenta);
            if (stages_) {
                stages_->apply(rhs, x,
                               [this](const Vector<T>& input, Vector<T>& output) { applyCorrection(input, output); });
                return;
            }
            applyCorrection(rhs, x);
        }

    private:
        /*!
         * @brief 将原预条件动作作用到右端并覆盖输出。
         * @param[in] rhs 当前校正右端。
         * @param[out] x 已分配的输出校正。
         */
        void applyCorrection(const Vector<T>& rhs, Vector<T>& x) { resources_.apply(rhs, x); }

        iteration::LocalRelaxationResources<T, I> resources_; //!< 局部块计划与校正资源。
        SmootherFactories factories_; //!< 独立前后平滑配置。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 当前成功准备的平滑资源。
    };
} // namespace emberfield::iteration
