/**
 * @file include/Backend/Solver/Smoother/BlockRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供以完整残差驱动局部块校正的平滑器。
 *
 * @details 组件共享同一份规范 CSR 快照，用完整矩阵计划计算残差，用局部块计划求校正，并按阻尼将其累加到近似解。
 */
#pragma once
#include <Backend/Solver/Preconditioner/BlockRelaxation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/BlockRelaxation.cuh>

namespace emberfield {
    /**
     * @struct emberfield::BlockRelaxationSmrOptions
     * @brief 配置块内求解、外层残差校正次数和阻尼。
     *
     * @details localSweeps_ 只控制单向 SOR 动作内部的扫描，outerSweeps_ 控制一次平滑调用
     * 重新计算完整残差并应用局部动作的次数。omega_ 用在块内，damping_ 缩放各次局部校正。
     * 显式分界按相邻位置定义连续块，其覆盖范围和长度在 setup 中验证。
     *
     * @tparam T 松弛权重与阻尼的实数类型。
     */
    template <linalg::Scalar T>
    struct BlockRelaxationSmrOptions {
        LocalRelaxation method_{LocalRelaxation::ForwardSor}; //!< 局部动作，默认 ForwardSor。
        T omega_{1}; //!< 块内有限松弛因子，SOR 与 SSOR 取 (0, 2)，Cholesky 取 1。默认 1。
        int localSweeps_{1}; //!< 单向 SOR 扫描次数，至少为 1。SSOR 和 Cholesky 固定为 1，默认 1。
        std::size_t blockSize_{32}; //!< 自动分块每块行数，取 1 至 128，默认 32。
        std::vector<std::size_t> blockOffsets_; //!< 可选行块边界，非空时 blockSize_ 须保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 局部准备中计量的设备字节预算，默认 512 MiB，须为正。
        int outerSweeps_{1}; //!< 每次平滑的完整残差校正次数，至少为 1，默认 1。
        T damping_{1}; //!< 缩放每轮块校正的有限正阻尼，默认 1。
    };

    /**
     * @class emberfield::BlockRelaxationSmoother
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
     *
     * @par 使用示例
     * 调用方已提供有效矩阵、同设备的右端及初始化过的近似解。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/BlockRelaxation.cuh>
     *
     * void smoothWithBlocks(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::BlockRelaxationSmrOptions<double> options;
     *     options.method_ = emberfield::LocalRelaxation::ForwardSor;
     *     options.blockSize_ = 16;
     *     options.localSweeps_ = 2;
     *     options.outerSweeps_ = 3;
     *     options.damping_ = 0.8;
     *     emberfield::BlockRelaxationSmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     // x 已完成三轮完整残差校正，每轮各块执行两次扫描。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockRelaxationSmoother final : public Smoother<T, I> {
    public:
        /*!
         * @brief 接收独立平滑配置并验证局部和外层参数。
         * @details 将同一配置的块内动作与外层参数分别保存。矩阵维度相关的分界检查留到 setup。
         * @param[in] options 分块、局部动作、外层轮数和阻尼。
         * @throws std::invalid_argument 局部参数、外层轮数或阻尼非法。
         */
        explicit BlockRelaxationSmoother(BlockRelaxationSmrOptions<T> options) :
            BlockRelaxationSmoother({options.method_, options.omega_, options.localSweeps_, options.blockSize_,
                                     std::move(options.blockOffsets_), options.maxDeviceBytes_},
                                    options.outerSweeps_, options.damping_) {}

        /*!
         * @brief 用已有局部配置与显式外层参数构造平滑器。
         * @details 默认局部配置使用 SSOR。构造阶段校验选项，设备资源由 setup 建立。
         * @param[in] options 局部动作、分块和设备预算。
         * @param[in] outerSweeps 每次调用的外层校正次数，至少为 1，默认 1。
         * @param[in] damping 有限正阻尼，默认 1。
         * @throws std::invalid_argument 局部配置、外层轮数或阻尼非法。
         */
        explicit BlockRelaxationSmoother(BlockRelaxationPreOptions<T> options = {}, int outerSweeps = 1,
                                         T damping = 1) :
            options_{options.method_,
                     options.omega_,
                     options.localSweeps_,
                     options.blockSize_,
                     std::move(options.blockOffsets_),
                     options.maxDeviceBytes_},
            outerSweeps_(outerSweeps), damping_(damping) {
            if (outerSweeps < 1 || !std::isfinite(damping) || damping <= 0) {
                throw std::invalid_argument("Invalid block smoother options");
            }
            const iteration::LocalRelaxationResources<T, I> validated(options_);
        }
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
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxationSmoother::setup", NvtxColor::Magenta);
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
} // namespace emberfield
