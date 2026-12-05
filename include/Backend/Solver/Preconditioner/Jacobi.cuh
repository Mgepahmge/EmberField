/**
 * @file include/Backend/Solver/Preconditioner/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将带权 Jacobi 平滑器封装为从零开始的预条件动作。
 *
 * @details JacobiPreOptions 控制从零开始的主体校正，前后平滑阶段由独立工厂配置。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
#include <Backend/Solver/Smoother/Jacobi.cuh>

namespace emberfield {
    /**
     * @struct emberfield::JacobiPreOptions
     * @brief 配置 Jacobi 预条件子的主体校正。
     *
     * @details 主体校正从零初值开始，执行固定次数的带权 Jacobi 扫描。
     * 前后平滑器各自的参数由工厂保存，阶段调用次数由 SmootherFactories 控制。
     *
     * @tparam T 松弛权重的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct JacobiPreOptions {
        int sweeps_{1}; //!< 主体校正的扫描次数，至少为 1。
        T weight_{1}; //!< 有限松弛权重，取 (0, 2)，默认为 1。
    };

    /**
     * @class emberfield::JacobiPreconditioner
     * @brief 复用同一个带权 Jacobi 平滑器生成固定扫描次数的校正。
     *
     * @details 构造接收独立的 JacobiPreOptions，默认一次扫描且权重为 1。
     * setup() 为有限系数的非空 CSR 方阵准备快照、矩阵运算计划、逆对角以及向量工作区。
     * 规范化后的各对角须非零且倒数有限。单次扫描时，校正等于加权逆对角乘输入。
     * 多次扫描还使用矩阵乘积修正当前近似解。扫描次数由配置固定，应用阶段无收敛判定。
     *
     * @par 准备、应用与复用
     * 成功准备后可释放原矩阵。矩阵系数或结构变化时重新准备。
     * 每次应用独立清零内部校正，调用平滑器，然后覆盖输出，因此输出原值无关且输入输出可共用向量。
     * 准备失败时保留上次成功状态。应用失败可能改变内部工作区，下一次应用重新清零校正。
     * 各调用须串行。用于 PCG 时须根据矩阵、权重及扫描次数确认预条件动作满足对称正定要求。
     *
     * @par 前后平滑
     * SmootherFactories 可分别配置前后阶段并控制调用次数。空工厂采用恒等平滑，
     * 次数为零时跳过对应阶段。启用前平滑时从零开始，再把原校正作用于剩余残差。
     * 后平滑沿用当前校正和原右端。setup 负责准备平滑器，候选失败保留上次成功状态。
     *
     * @tparam T 实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 当前 CUDA 设备与输入矩阵及右端的设备一致。原校正执行两次扫描，后平滑独立调用两次。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Jacobi.cuh>
     * #include <vector>
     *
     * std::vector<double> readJacobiCorrection(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs) {
     *     const emberfield::JacobiPreOptions<double> correctionOptions{2, 0.75};
     *     emberfield::JacobiPreconditioner<double>::SmootherFactories stages;
     *     stages.post_ = [] {
     *         return std::make_unique<emberfield::Jacobi<double>>(emberfield::JacobiSmrOptions<double>{1, 0.5});
     *     };
     *     stages.postApplications_ = 2;
     *     emberfield::JacobiPreconditioner<double> action(correctionOptions, std::move(stages));
     *     action.setup(matrix);
     *
     *     emberfield::Vector<double> correction(matrix.rowCount());
     *     action.apply(rhs, correction);
     *
     *     std::vector<double> output(correction.size());
     *     correction.copyToHost(output);
     *     return output;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class JacobiPreconditioner final : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑工厂与调用次数。

        /**
         * @brief 保存并校验 Jacobi 主体校正配置。
         *
         * @details 先构造一个未绑定矩阵的验证实例。扫描次数和权重通过检查后，
         * 选项将用于之后各次 setup。此阶段只保存配置。
         *
         * @param[in] options 主体校正的 Jacobi 参数，默认一次扫描且权重为 1。
         * @param[in] factories 独立的前后平滑配置，空工厂对应恒等平滑。
         * @throws std::invalid_argument 扫描次数小于 1，或权重非有限或不在 (0, 2) 内。
         */
        explicit JacobiPreconditioner(JacobiPreOptions<T> options = {}, SmootherFactories factories = {}) :
            options_(options), factories_(std::move(factories)) {
            const Jacobi<T, I> validated(options.sweeps_, options.weight_);
        }

        /*!
         * @brief 为给定 CSR 方阵准备可复用的预条件动作。
         *
         * @details 在矩阵设备上创建候选平滑器和校正向量，然后准备平滑器的规范快照、逆对角和执行计划。
         * 整个准备完成后提交候选状态，旧状态在准备失败时仍可用。
         *
         * 启用的前后平滑器也在候选阶段完成准备，其工厂和 setup 异常向上传播。
         *
         * @param[in] matrix 准备所依据的 CSR 方阵。
         * @pre 矩阵的外部写入已完成，同一实例上的操作串行进行。
         * @throws std::invalid_argument 矩阵形状、系数或规范化后的对角及其倒数不满足要求。
         * @throws std::length_error 矩阵尺寸超出执行计划支持的范围。
         * @throws std::bad_alloc 无法分配主机状态。
         * @throws CudaError CUDA 设备操作失败。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix.rowCount(), options_);
            next->smoother_.setup(matrix);
            auto stages = iteration::PreconditionerSmoothing<T, I>::prepare(matrix, factories_);
            state_ = std::move(next);
            stages_ = std::move(stages);
        }

        /*!
         * @brief 将已准备的预条件动作作用到输入向量。
         *
         * @details 清零独立工作向量，以其作为 Jacobi 的初始近似解执行配置的全部扫描。
         * 平滑器返回后才复制到输出。输入输出别名可用，输出原值无需初始化。
         *
         * 已配置的前后平滑会与原校正组合。组合完成后才复制到输出。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 接收校正量的已分配向量。
         * @pre 已成功 setup。向量长度等于准备时的矩阵阶数，并在同一设备分配。冲突的外部异步访问已结束。
         * @throws std::logic_error 实例尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws CudaError CUDA 设备操作失败。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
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
        void applyCorrection(const Vector<T>& rhs, Vector<T>& x) {
            if (!state_) {
                throw std::logic_error("Jacobi preconditioner requires setup");
            }
            auto& state = *state_;
            iteration::validateVectors(state.correction_.size(), state.correction_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(state.correction_.deviceId());
            linalg::detail::zero(state.correction_.deviceData(), state.correction_.size());
            state.smoother_.apply(rhs, state.correction_);
            x.copyDataFrom(state.correction_);
        }

        /**
         * @struct emberfield::JacobiPreconditioner::State
         * @brief 将已准备的 Jacobi 实例与同设备的独立校正缓冲区共同持有。
         */
        struct State {
            Jacobi<T, I> smoother_; //!< 已准备的平滑器。
            Vector<T> correction_; //!< 每次调用从零开始的工作向量。
            /*!
             * @brief 在当前设备创建候选校正缓冲区与待绑定的平滑器。
             * @param[in] size 校正向量长度。
             * @param[in] options 已校验的主体校正配置。
             * @throws CudaError 校正向量分配失败。
             */
            State(std::size_t size, JacobiPreOptions<T> options) :
                smoother_(options.sweeps_, options.weight_), correction_(size) {}
        };

        JacobiPreOptions<T> options_; //!< 主体校正配置。
        std::unique_ptr<State> state_; //!< 最近成功准备的状态。
        SmootherFactories factories_; //!< 独立前后平滑配置。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 当前成功准备的平滑资源。
    };
} // namespace emberfield
