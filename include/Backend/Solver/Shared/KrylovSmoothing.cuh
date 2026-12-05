/**
 * @file include/Backend/Solver/Shared/KrylovSmoothing.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 复用 CG 与 BiCGStab 平滑的矩阵准备和写回流程。
 *
 * @details Backend 适配器保留给定初值的语义，向 Core 逐项传递平滑预算、停止阈值和刷新间隔。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Shared/KrylovWorkspace.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <cmath>
#include <memory>

namespace emberfield::iteration {
    /**
     * @class emberfield::iteration::KrylovSmoothing
     * @brief 从给定近似解执行有界 CG 或 BiCGStab 更新。
     *
     * @details 两个分支共用准备、输入暂存和写回生命周期。编译期按算法选择规范 CSR 上下文和对应工作向量。
     * 构造只校验平滑配置，setup() 在矩阵所属设备建立完整候选，成功后才替换旧状态。
     * 矩阵内容变化时需重新准备，原输入矩阵在成功准备后可释放。
     *
     * @par 算法与外层契约
     * 内部使用恒等预条件和零相对容差。零预算只检查初值，预算耗尽保留近似解。
     * CG 的对称正定前提由调用方保证。递推系数可能随输入改变，外层需要考虑整个组合的线性及对称性。
     *
     * @par 借用与写回
     * 输入与初值先复制到各自的工作向量，支持外部向量别名。只有收敛或预算耗尽才开始写回。
     * 递推中断和非有限报告转为异常，内部向量可在失败前更新。同一实例须串行使用。
     *
     * @tparam T 实数精度。
     * @tparam I CSR 索引类型。
     * @tparam Options 提供预算、绝对容差及刷新周期的平滑配置类型。
     * @tparam ConjugateGradient 为 true 时使用 CG，否则使用 BiCGStab。
     *
     * @par 使用示例
     * 矩阵满足所选算法的条件，rhs 和已初始化的 x 同设备且与矩阵等阶。
     * 通过公开别名使用适配器，后续阶段可直接借用更新后的 x。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/Cg.cuh>
     *
     * void smoothKrylov(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     const emberfield::CgSmrOptions<double> options{3, 1e-10, 20};
     *     emberfield::CgSmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I, class Options, bool ConjugateGradient>
    class KrylovSmoothing final : public Smoother<T, I> {
        using Resources =
            std::conditional_t<ConjugateGradient, iteration::CgResources<T, I>, iteration::BiCgStabResources<T, I>>;

    public:
        /**
         * @brief 保存并校验平滑配置。
         * @param[in] options 单次迭代预算、绝对容差及真实残差刷新周期。
         * @throws std::invalid_argument 预算为负、容差非有限或为负，或刷新周期小于 1。
         */
        explicit KrylovSmoothing(Options options = {}) : options_(options) {
            if (options.maxIterations_ < 0 || options.residualRefreshInterval_ < 1 ||
                !std::isfinite(options.absoluteTolerance_) || options.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid Krylov smoothing options");
            }
        }

        /**
         * @brief 建立与矩阵绑定的 Krylov 资源。
         *
         * @details 验证非空方阵，在所属设备构造规范矩阵上下文及对应递推的工作向量。
         * 完整候选建立后才提交，失败时可继续使用最近成功状态。
         *
         * @param[in] matrix 有限系数的非空 CSR 方阵。
         * @pre 外部矩阵写入已完成，实例空闲。
         * @throws std::invalid_argument 矩阵形状或规范化后的系数不合要求。
         * @throws std::length_error 超出所需运算的尺寸范围。
         * @note 设备、数学库和内存分配错误向调用方传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            state_ = std::make_unique<Resources>(matrix);
        }

        /*!
         * @brief 从当前近似解执行平滑并提交可用结果。
         *
         * @details 验证维度和设备后，暂存右端与初值。Core 接收显式迭代参数及借用工作区，
         * 正常收敛或用完预算时复制近似解到原输出分配。数值失败发生在写回前。
         *
         * @param[in] rhs 右端项，可与 x 引用同一向量。
         * @param[in,out] x 已初始化的近似解，返回时保存平滑结果。
         * @pre setup 已成功，向量与矩阵同设备、等阶。外部冲突访问已完成。
         * @throws std::logic_error 尚未成功准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws std::runtime_error 算法报告递推中断或非有限状态。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            if (!state_) {
                throw std::logic_error("Krylov smoother requires setup");
            }
            auto& state = *state_;
            iteration::validateVectors(state.x_.size(), state.x_.deviceId(), rhs, x);
            state.rhs_.copyDataFrom(rhs);
            state.x_.copyDataFrom(x);
            auto operations = state.context_.operations();
            auto observe = [](const IterationInfo<T>&) noexcept {};
            IdentityAction identity;
            SolveResult<T> result;
            if constexpr (ConjugateGradient) {
                result =
                    algorithms::cg(options_.maxIterations_, T(0), options_.absoluteTolerance_,
                                   options_.residualRefreshInterval_, operations, identity, state.workspace(), observe);
            }
            else {
                result = algorithms::biCgStab(options_.maxIterations_, T(0), options_.absoluteTolerance_,
                                              options_.residualRefreshInterval_, operations, identity,
                                              state.workspace(), observe);
            }
            if (result.status_ != SolveStatus::Converged && result.status_ != SolveStatus::MaxIterations) {
                throw std::runtime_error("Krylov smoothing failed");
            }
            x.copyDataFrom(state.x_);
        }

    private:
        /**
         * @struct emberfield::iteration::KrylovSmoothing::IdentityAction
         * @brief 在内部设备工作向量间复制数据，向 Core 提供恒等预条件动作。
         */
        struct IdentityAction {
            /*!
             * @brief 把源向量覆盖复制到目标分配。
             * @param[in] source 输入向量。
             * @param[out] target 同设备且等长的输出向量。
             * @note 复制异常向上层传播。
             */
            void apply(const Vector<T>& source, Vector<T>& target) { target.copyDataFrom(source); }
        };

        Options options_; //!< 平滑预算及真实残差配置。
        std::unique_ptr<Resources> state_; //!< 与求解器共用表示的独占矩阵计划和向量。
    };
} // namespace emberfield::iteration
