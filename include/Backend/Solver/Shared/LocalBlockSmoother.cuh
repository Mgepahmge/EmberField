/**
 * @file include/Backend/Solver/Shared/LocalBlockSmoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理分块平滑器共享的准备状态和工作区。
 */
#pragma once
#include <Backend/Solver/Shared/LocalRelaxation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/BlockRelaxation.cuh>
#include <cmath>

namespace emberfield::iteration {
    /**
     * @class emberfield::iteration::LocalBlockSmoother
     * @brief 从已有近似解执行固定轮数的分块残差校正。
     *
     * @details 每轮用完整矩阵计算 r = b - A*x，对 r 施加已准备的块内近似逆，再把阻尼乘校正
     * 累加到 x。跨块耦合参与残差计算，块内动作只使用各块的主子矩阵。下一轮使用前一轮更新后的 x。
     * 外层轮数固定，块内扫描规则由所选动作决定。
     *
     * @par 输入条件
     * 输入须为有限系数的非空 CSR 方阵。规范化后各对角须非零且倒数有限。
     * SSOR 与 Cholesky 还要求正对角并通过数值对称性检查，Cholesky 进一步检查局部块的正有限主元。
     * 作为外层方法的平滑阶段使用时，调用方负责验证整个组合的数值适用性。
     *
     * @par 资源与失败边界
     * setup() 在矩阵设备准备规范快照、乘法计划、局部块执行资源和四个复用向量。
     * 完整残差上下文和局部动作共享该只读快照。成功后调用方可释放原矩阵，系数或结构变化后重新准备。
     * 候选准备失败保留上一成功状态。apply() 暂存 rhs 和初值，允许两者别名。
     * 最终输出通过有限性检查后才开始写回。失败时内部缓存可能更新，各调用须串行。
     *
     * @tparam T 系数及向量的实数精度。
     * @tparam I CSR 索引类型。
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class LocalBlockSmoother : public Smoother<T, I> {
    protected:
        /*!
         * @brief 校验并保存局部动作、外层轮数和阻尼。
         * @param[in] options 固定局部动作的参数。
         * @param[in] outerSweeps 完整残差校正次数，至少为 1。
         * @param[in] damping 有限正阻尼。
         * @throws std::invalid_argument 局部参数、轮数或阻尼非法。
         */
        LocalBlockSmoother(LocalRelaxationParameters<T> options, int outerSweeps, T damping) :
            options_(std::move(options)), outerSweeps_(outerSweeps), damping_(damping) {
            if (outerSweeps < 1 || !std::isfinite(damping) || damping <= 0) {
                throw std::invalid_argument("Invalid block smoother options");
            }
            const iteration::LocalRelaxationResources<T, I> validated(options_);
        }

        LocalBlockSmoother(LocalBlockSmoother&&) noexcept = default; //!< 转移固定配置和已准备状态。
        LocalBlockSmoother& operator=(LocalBlockSmoother&&) noexcept = default; //!< 替换固定配置和已准备状态。

    public:
        /*!
         * @brief 为给定 CSR 方阵建立平滑状态。
         *
         * @details
         * 在所属设备构造候选状态，将同一快照交给完整残差计划和局部块准备流程。随后使用同一组资源处理后续右端。候选全部准备完毕后才替换旧状态。
         *
         * @param[in] matrix 用于准备的 CSR 方阵。
         * @pre 调用方已经完成矩阵的外部写入，同一实例正处于空闲状态。
         * @throws std::invalid_argument 矩阵形状、数值、分块边界、对角、对称性或局部主元检查失败。
         * @throws std::length_error 矩阵尺寸、扫描容量或局部设备预算超限。
         * @throws CudaError 设备切换或运算失败。
         * @note 分配及数学库错误向调用方传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockSmoother::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix, options_);
            state_ = std::move(next);
        }

        /*!
         * @brief 从给定近似解执行平滑并写回更新结果。
         *
         * @details 在所属设备先保存右端和初值，再将内部向量、矩阵原语和局部动作交给 Core
         * 完成固定轮数的校正。最后验证内部解的有限性并写回原有输出分配。两个输入已在写回前暂存，支持别名。
         *
         * @param[in] rhs 右端项。
         * @param[in,out] x 进入时保存已初始化的近似解，返回时保存更新后的解。
         * @pre 已成功 setup。向量长度和设备与准备矩阵一致，冲突的外部异步访问已完成。对同一实例串行调用。
         * @throws std::logic_error 尚未完成准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws std::runtime_error 局部动作或最终校正出现非有限值。
         * @note 复制和运算异常直接传播。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalBlockSmoother::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Block smoother requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(s.x_.deviceId());
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto operations = s.context_.operations();
            algorithms::blockRelaxationSweeps(outerSweeps_, damping_, operations, s.local_, s.rhs_, s.x_, s.residual_,
                                              s.correction_);
            if (!linalg::detail::finiteValues(s.x_.size(), s.x_.deviceData())) {
                throw std::runtime_error("Nonfinite block smoother result");
            }
            x.copyDataFrom(s.x_);
        }

    private:
        /**
         * @struct emberfield::LocalBlockSmoother::State
         * @brief 独占工作区与执行资源，局部动作及完整矩阵计划共享规范 CSR 快照。
         */
        struct State {
            iteration::LocalRelaxationResources<T, I> local_; //!< 局部近似逆，与完整残差上下文共享只读快照。
            linalg::IterationContext<T, I> context_; //!< 完整A残差上下文，共享同一已发布快照。
            Vector<T> rhs_, //!< 右端项快照。
                x_, //!< 当前近似解。
                residual_, //!< 当前残差。
                correction_; //!< 局部块产生的校正。

            /*!
             * @brief 从输入 CSR 创建规范快照并交给状态构造流程。
             * @param[in] a 输入系数矩阵。
             * @param[in] o 已校验的局部分块参数。
             * @pre 当前设备与输入矩阵的设备一致。
             * @note 快照与局部资源创建的异常向上层传播。
             */
            State(const CsrMatrix<T, I>& a, const iteration::LocalRelaxationParameters<T>& o) :
                State(linalg::detail::freezeCanonical(a), o) {}

            /*!
             * @brief 用共享的规范快照准备完整矩阵运算及局部块。
             * @param[in] a 按值接收的规范 CSR 快照。
             * @param[in] o 已校验的局部分块参数。
             * @pre 当前设备与快照的设备一致。
             * @note 准备失败时销毁候选状态中已建立的成员资源。
             */
            State(linalg::detail::CanonicalCsrSnapshot<T, I> a, const iteration::LocalRelaxationParameters<T>& o) :
                local_(o), context_(a), rhs_(a.matrix().rowCount()), x_(a.matrix().rowCount()),
                residual_(a.matrix().rowCount()), correction_(a.matrix().rowCount()) {
                local_.setupSnapshot(std::move(a));
            }
        };

        iteration::LocalRelaxationParameters<T> options_; //!< 固定局部配置。
        int outerSweeps_; //!< 固定全局残差校正次数。
        T damping_; //!< 固定正缩放。
        std::unique_ptr<State> state_; //!< 最近成功状态。
    };
} // namespace emberfield::iteration
