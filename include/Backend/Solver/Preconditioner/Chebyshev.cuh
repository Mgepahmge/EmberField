/**
 * @file include/Backend/Solver/Preconditioner/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供固定阶的 Chebyshev 预条件校正。
 *
 * @details 主体复用同一份固定次数平滑状态，并可独立配置前后平滑工厂。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Options.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
#include <Backend/Solver/Smoother/Chebyshev.cuh>

namespace emberfield {
    /**
     * @class emberfield::ChebyshevPreconditioner
     * @brief 将固定阶的对角缩放 Chebyshev 半迭代封装为覆盖式预条件校正。
     *
     * @details 主体复用 ChebyshevSmoother，每次从独立的零初值出发执行配置的固定轮数。
     * 输出原值不参与本次校正，因此同一右端的结果不依赖之前的应用历史。
     * 矩阵计划和迭代工作区由主体平滑器持有，预条件子另持有校正向量及可选的前后平滑资源。
     *
     * @par 矩阵条件与谱区间
     * 主体要求非空有限 CSR 方阵，规范化后的对角须为正且倒数有限。区间针对 D⁻¹A，
     * 其中 D 为矩阵对角部分。默认两个端点均为零，主体平滑器在 setup() 中计算 D⁻¹A 的最大绝对行和，
     * 乘 1.01 得到上端点，再乘 spectralLowerFraction_ 得到目标谱段的下端点。
     * 显式填写两个有效正端点可直接指定区间。区间始终针对主体的对角缩放算子。
     * 前后平滑器各自准备状态与参数，调用次数独立于主体的 sweeps_。
     * 用于 PCG 时，调用方须保证系数矩阵及包含可选前后平滑在内的完整预条件动作满足对称正定契约。
     *
     * @par 前后平滑
     * SmootherFactories 分别配置前后组件及各自的调用次数。空工厂或零次数省略对应阶段。
     * 前平滑从零开始，主体对前平滑后的真实残差生成增量并累加到已有校正。
     * 后平滑使用原右端及已有校正继续更新。工厂返回尚未准备的独占组件，
     * 按引用捕获的对象须覆盖所有会调用工厂的 setup()。
     *
     * @par 准备、应用与复用
     * setup() 准备主体和启用的阶段后一起提交，准备失败保留上一次成功状态。成功后可释放原矩阵，
     * 同一矩阵的多组右端可复用这些计划。矩阵结构或数值变化后须重新准备并核对区间。
     * apply() 支持 rhs 与输出别名，主体及已启用阶段完成后才开始写回。异常可能改变内部缓存，
     * 同一实例上的操作须串行。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型，默认 int。
     * @see emberfield::ChebyshevPreOptions
     * @see emberfield::algorithms::chebyshevSmooth
     *
     * @par 使用示例
     * 矩阵满足主体的对角要求，右端和已分配的 correction 与矩阵同阶同设备。
     * 本例自动选段，为固定三轮主体校正增加一次 Jacobi 后平滑。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Chebyshev.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     * #include <memory>
     * #include <utility>
     *
     * void applyChebyshevCorrection(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& correction) {
     *     emberfield::ChebyshevPreOptions<double> options;
     *     options.sweeps_ = 3;
     *     const emberfield::JacobiSmrOptions<double> smoothing{1, 0.75};
     *     emberfield::ChebyshevPreconditioner<double>::SmootherFactories factories;
     *     factories.post_ = [smoothing] {
     *         return std::make_unique<emberfield::Jacobi<double>>(smoothing);
     *     };
     *     emberfield::ChebyshevPreconditioner<double> action(options, std::move(factories));
     *     action.setup(matrix);
     *     action.apply(rhs, correction);
     *     // correction 保存主体校正及随后的一轮 Jacobi 更新。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class ChebyshevPreconditioner final : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑工厂与调用次数。

        /**
         * @brief 保存并校验 Chebyshev 主体校正配置。
         *
         * @details 先构造一个未绑定矩阵的验证实例。扫描次数及显式区间或自动选段比例通过检查后，
         * 选项将用于之后各次 setup。此阶段只保存配置。
         *
         * @param[in] options 主体校正的区间选择方式与固定次数。
         * @param[in] factories 独立的前后平滑配置，空工厂对应恒等平滑。
         * @throws std::invalid_argument 扫描次数小于 1，显式谱区间或自动选段比例不合法。
         */
        explicit ChebyshevPreconditioner(ChebyshevPreOptions<T> options, SmootherFactories factories = {}) :
            options_(options), factories_(std::move(factories)) {
            const ChebyshevSmoother<T, I> validated(ChebyshevSmrOptions<T>{
                options.lowerEigenvalue_, options.upperEigenvalue_, options.sweeps_, options.spectralLowerFraction_});
        }

        /*!
         * @brief 为给定 CSR 方阵准备可复用的预条件动作。
         *
         * @details 在矩阵设备上创建候选平滑器和校正向量，然后准备平滑器的规范快照、正对角倒数和执行计划。
         * 主体的 setup() 根据配置计算或保存谱区间，候选区间与主体矩阵绑定。
         * 整个准备完成后提交候选状态，旧状态在准备失败时仍可用。
         *
         * 启用的前后平滑器也在候选阶段完成准备，其工厂和 setup 异常向上传播。
         *
         * @param[in] matrix 准备所依据的 CSR 方阵。
         * @pre 矩阵的外部写入已完成，同一实例上的操作串行进行。
         * @throws std::invalid_argument 矩阵或对角不满足要求，或主体估计的谱区间不可表示。
         * @throws std::length_error 矩阵尺寸超出执行计划支持的范围。
         * @throws std::bad_alloc 无法分配主机状态。
         * @throws CudaError CUDA 设备操作失败。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::ChebyshevPreconditioner::setup", NvtxColor::Magenta);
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
         * @details 清零独立工作向量，以其作为 Chebyshev 的初始近似解执行配置的全部扫描。
         * 平滑器返回后才复制到输出。输入输出别名可用，输出原值无需初始化。
         *
         * 已配置的前后平滑会与原校正组合。组合完成后才复制到输出。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 接收校正量的已分配向量。
         * @pre 已成功 setup。向量长度等于准备时的矩阵阶数，并在同一设备分配。冲突的外部异步访问已结束。
         * @throws std::logic_error 实例尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws std::runtime_error 主体平滑得到的末态含非有限分量。
         * @throws CudaError CUDA 设备操作失败。
         * @note 已配置组件的异常向上传播。应用前的就绪状态仍可用于后续调用。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::ChebyshevPreconditioner::apply", NvtxColor::Magenta);
            if (stages_) {
                stages_->apply(rhs, x,
                               [this](const Vector<T>& input, Vector<T>& output) { applyCorrection(input, output); });
                return;
            }
            applyCorrection(rhs, x);
        }

    private:
        /*!
         * @brief 从零计算主体预条件校正并覆盖输出。
         *
         * @details 清零主体独占向量，以其作为 Chebyshev 平滑的初值。
         * 平滑成功后将校正复制到输出，下一次调用重新清零该工作向量。
         *
         * @param[in] rhs 原右端或前平滑后的真实残差。
         * @param[out] x 接收主体校正的已分配向量。
         * @throws std::logic_error 主体尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @note 平滑、设备和复制异常向上传播。
         */
        void applyCorrection(const Vector<T>& rhs, Vector<T>& x) {
            if (!state_) {
                throw std::logic_error("Chebyshev preconditioner requires setup");
            }
            auto& state = *state_;
            iteration::validateVectors(state.correction_.size(), state.correction_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(state.correction_.deviceId());
            linalg::detail::zero(state.correction_.deviceData(), state.correction_.size());
            state.smoother_.apply(rhs, state.correction_);
            x.copyDataFrom(state.correction_);
        }

        /**
         * @struct emberfield::ChebyshevPreconditioner::State
         * @brief 将已准备的 Chebyshev 实例与同设备的独立校正缓冲区共同持有。
         */
        struct State {
            ChebyshevSmoother<T, I> smoother_; //!< 已准备的平滑器。
            Vector<T> correction_; //!< 每次调用从零开始的工作向量。

            /*!
             * @brief 在当前设备创建候选校正缓冲区与待绑定的平滑器。
             * @param[in] size 校正向量长度。
             * @param[in] options 已校验的主体校正配置。
             * @throws CudaError 校正向量分配失败。
             */
            State(std::size_t size, ChebyshevPreOptions<T> options) :
                smoother_({options.lowerEigenvalue_, options.upperEigenvalue_, options.sweeps_,
                           options.spectralLowerFraction_}),
                correction_(size) {}
        };

        ChebyshevPreOptions<T> options_; //!< 主体校正配置。
        std::unique_ptr<State> state_; //!< 最近成功准备的状态。
        SmootherFactories factories_; //!< 独立前后平滑配置。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 当前成功准备的平滑资源。
    };
} // namespace emberfield
