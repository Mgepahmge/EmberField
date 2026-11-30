/**
 * @file include/Backend/Solver/Smoother/BlockRelaxationSmoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在多重网格层使用固定次数的分块残差校正。
 *
 * @details
 * 平滑器准备完整矩阵的迭代上下文及共享规范快照的局部近似逆。以当前近似解计算残差，对残差应用局部块动作，再按阻尼系数修正当前解。
 *
 * 输入初值参与每次计算，内部残差、校正和候选解由组件持有。检查有限性后将结果写回调用者。
 */
#pragma once
#include <Backend/Solver/Preconditioner/BlockRelaxation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/BlockRelaxation.cuh>

namespace emberfield {
    /**
     * @class emberfield::BlockRelaxationSmoother
     * @brief 用完整矩阵残差驱动多轮局部块校正。
     *
     * @details 对矩阵的一份规范快照同时建立全局矩阵向量积和局部块近似逆。
     * 每轮从调用方给出的近似解出发，重新计算全局残差，再按阻尼系数累加一次局部块校正。
     * 局部扫描方向和次数由块选项决定，外扫描次数决定重新计算全局残差的次数。
     *
     * @par 使用边界
     * 平滑器实现固定次数的迭代动作，供 AMG 层的预平滑或后平滑调用。
     * 选用何种块近似及阻尼由调用方决定，整体收敛和正定性取决于算子和循环的组合。
     *
     * @par 资源与失败
     * setup 成功才替换已准备的快照和工作区。apply 先在暂存向量中完成校正，通过有限值检查后写回。
     * 同一实例在执行期间独占其资源，调用方须串行调用。
     *
     * @tparam T 设备矩阵与向量的实数类型。
     * @tparam I CSR 行偏移和列号的索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // matrix 为方阵，rhs 和 x 为同设备、相容长度的向量，x 已含初值。
     * emberfield::BlockRelaxationSmoother<double> smoother(options, 2, 1.0);
     * smoother.setup(matrix);
     * smoother.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockRelaxationSmoother final : public Smoother<T, I> {
    public:
        /*!
         * @brief 固定局部动作和外扫描数。
         *
         * @details
         * 保存局部块动作参数及完整残差校正的外扫描次数。正有限阻尼对每轮块校正统一缩放，局部预条件配置由相应组件验证。
         *
         * 构造时尚无绑定矩阵。setup 成功后按配置重复对传入的近似解平滑，不将内层块扫描次数与外层残差刷新次数混用。
         *
         * @throws std::invalid_argument 外扫描次数、阻尼或局部块配置非法。
         *
         * @param[in] options 局部配置。
         * @param[in] outerSweeps 全局残差刷新次数。
         * @param[in] damping 校正缩放，正有限。
         * @pre 外扫描正，配置合法。
         * @note 无返回值。
         * @code{.cpp}
         * BlockRelaxationSmoother<double> s(options, 1, 1.0);
         * @endcode
         */
        explicit BlockRelaxationSmoother(BlockRelaxationOptions<T> options = {}, int outerSweeps = 1, T damping = 1) :
            options_(std::move(options)), outerSweeps_(outerSweeps), damping_(damping) {
            if (outerSweeps < 1 || !std::isfinite(damping) || damping <= 0) {
                throw std::invalid_argument("Invalid block smoother options");
            }
            BlockRelaxation<T, I> validate(options_);
        }
        /*!
         * @brief 为块平滑准备共享矩阵和两类执行资源。
         *
         * @details
         * 对输入矩阵冻结规范快照，以该快照同时准备计算全局残差的上下文和局部预条件子。内部工作向量保存输入、近似解、残差与局部校正。
         *
         * 成功后各次平滑按给定初值复用相同状态。更换矩阵必须重新准备；配置的外扫次数和阻尼对同一实例保持固定。
         * @param[in] matrix 有限非空方阵。
         * @pre 满足局部动作条件。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * s.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxationSmoother::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix, options_);
            state_ = std::move(next);
        }
        /*!
         * @brief 从给定初值执行固定次数的分块校正。
         *
         * @details
         * 复制输入 rhs 和初始 x 到内部向量，Core
         * 每轮先以完整矩阵计算残差，再应用块近似逆并按阻尼校正。由于重新计算全局残差，块外耦合会影响下一轮校正。
         *
         * 此动作保留初值的作用，适合 AMG 前平滑或后平滑。检查最终向量有限性后才写回原 x；setup
         * 负责提供与矩阵同源的局部和全局资源。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出解。
         * @pre setup成功，尺寸设备匹配，输入有限。
         * @note 本函数无返回值。
         * @throws std::logic_error 未setup。
         * @throws std::runtime_error 非有限结果。
         *
         * @code{.cpp}
         * s.apply(b, x);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxationSmoother::apply", NvtxColor::Magenta);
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
         * @struct emberfield::BlockRelaxationSmoother::State
         * @brief 独占局部动作、完整残差上下文和缓存。
         * @code{.cpp}
         * State s(a, o);
         * @endcode
         */
        struct State {
            BlockRelaxation<T, I> local_; //!< 局部近似逆，与完整残差上下文共享只读快照。
            linalg::IterationContext<T, I> context_; //!< 完整A残差上下文，共享同一已发布快照。
            Vector<T> rhs_, //!< 右端项快照。
                x_, //!< 当前近似解。
                residual_, //!< 当前残差。
                correction_; //!< 局部块产生的校正。
            /*!
             * @brief 构建候选。
             * @param[in] a 输入。
             * @param[in] o 配置。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * State s(a, o);
             * @endcode
             */
            State(const CsrMatrix<T, I>& a, const BlockRelaxationOptions<T>& o) :
                State(linalg::detail::freezeCanonical(a), o) {}
            /*!
             * @brief 共享一次规范化的快照。
             * @param[in] a 快照。
             * @param[in] o 固定配置。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * State s(frozen, o);
             * @endcode
             */
            State(linalg::detail::CanonicalCsrSnapshot<T, I> a, const BlockRelaxationOptions<T>& o) :
                local_(o), context_(a), rhs_(a.matrix().rowCount()), x_(a.matrix().rowCount()),
                residual_(a.matrix().rowCount()), correction_(a.matrix().rowCount()) {
                local_.setupSnapshot(std::move(a));
            }
        };
        BlockRelaxationOptions<T> options_; //!< 固定局部配置。
        int outerSweeps_; //!< 固定全局残差校正次数。
        T damping_; //!< 固定正缩放。
        std::unique_ptr<State> state_; //!< 最近成功状态。
    };
} // namespace emberfield
