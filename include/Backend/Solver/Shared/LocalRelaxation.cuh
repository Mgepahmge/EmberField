/**
 * @file include/Backend/Solver/Shared/LocalRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理分块平滑器和预条件子共享的局部校正资源。
 *
 * @details 资源所有者根据固定配置建立块分界及执行计划，持有规范快照，并提供可重复应用的覆盖式校正。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Backend/Solver/Shared/LocalBlockExecution.cuh>
#include <Backend/Solver/Shared/LocalRelaxationMethod.cuh>
#include <cmath>

namespace emberfield {
    namespace iteration {
        /**
         * @struct emberfield::iteration::LocalRelaxationParameters
         * @brief 记录两种分块组件共用的局部准备参数。
         *
         * @details 空分界表时按 blockSize_ 生成连续行块，末块可缩短。显式分界须覆盖 0 到矩阵阶数，
         * 相邻差在 1 到 128 之间。预算包含源矩阵快照估计、局部资源和显式计量的准备空间。
         * 旧状态与候选并存的内存由调用方另行考虑。
         *
         * @tparam T 块内松弛权重的实数精度。
         */
        template <linalg::Scalar T>
        struct LocalRelaxationParameters {
            LocalRelaxation method_{LocalRelaxation::Ssor}; //!< 固定局部动作。
            T omega_{1}; //!< SOR/SSOR松弛因子，有限且0<omega<2；Cholesky必须为1。
            int localSweeps_{1}; //!< SOR固定单向扫描次数；SSOR/Cholesky必须为1。
            std::size_t blockSize_{32}; //!< 连续分块行数1..128，末块可短。
            std::vector<std::size_t> blockOffsets_; //!< 可选连续分界；使用时blockSize必须保持默认32。
            std::size_t maxDeviceBytes_{536870912}; //!< 候选状态增量预算；旧状态并存及库内部临时资源不在硬上限内。
        };

        /**
         * @class emberfield::iteration::LocalRelaxationResources
         * @brief 准备规范系数快照及固定分块校正计划。
         *
         * @details setup() 接收普通 CSR，检查原始快照估计后执行规范化。已有规范快照时可调用
         * setupSnapshot()，分块平滑器用此入口与完整矩阵残差计划共享只读快照。两条路径均建立连续行块，
         * 构造独占的 LocalBlockExecution，并在候选资源全部就绪后替换当前状态。
         *
         * @par 数值条件与结果
         * 所有动作要求规范矩阵有非零有限对角和有限倒数。SSOR 与 Cholesky 还要求正对角及数值对称性，
         * Cholesky 继续检查各块因子的正有限主元。apply() 对给定输入返回从零计算的校正，
         * 平滑器可将完整系统残差交给该接口，再由外层累加校正。
         *
         * @par 生命周期
         * 准备失败后保留最近成功状态。矩阵或分块配置变化后应建立匹配的新状态。
         * 同一实例上的准备和应用须串行。应用阶段支持外部向量别名，校正经过有限性检查后才开始写回。
         *
         * @tparam T 系数和向量的实数精度。
         * @tparam I CSR 索引类型。
         *
         * @par 使用示例
         * matrix 是至少一行的有限 CSR 方阵，满足正对角和 SSOR 数值对称性要求。rhs 和 x 等阶且同设备。
         * @code{.cpp}
         * #include <Backend/Solver/Shared/LocalRelaxation.cuh>
         *
         * void applyLocalRelaxation(const emberfield::CsrMatrix<double>& matrix,
         *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
         *     emberfield::iteration::LocalRelaxationParameters<double> options;
         *     options.blockSize_ = 16;
         *     emberfield::iteration::LocalRelaxationResources<double, int> resources(options);
         *     resources.setup(matrix);
         *     resources.apply(rhs, x);
         *     // x 保存覆盖式校正，可交给后续运算。
         * }
         * @endcode
         */
        template <linalg::Scalar T, CsrIndex I>
        class LocalRelaxationResources {
        public:
            /**
             * @brief 保存局部选项并校验与矩阵无关的约束。
             * @param[in] options 动作、分块设置和候选资源预算。
             * @throws std::invalid_argument 动作、权重、扫描数、块大小、预算或选项组合非法。
             */
            explicit LocalRelaxationResources(LocalRelaxationParameters<T> options) : options_(std::move(options)) {
                validateOptions();
            }

            /**
             * @brief 从普通 CSR 创建规范快照并准备局部计划。
             *
             * @details 检查输入形状与原存储条目数对应的快照费用，再创建规范快照。
             * 后续由 setupSnapshot() 检查实际规范快照及局部计算需求，成功后提交候选。
             *
             * @param[in] matrix 借用的有限非空 CSR 方阵。
             * @pre 矩阵外部写入已完成，实例空闲。
             * @throws std::length_error 快照估计、实际容量或候选资源预算超限。
             * @throws std::invalid_argument 矩阵形状、分界或局部数值条件不满足。
             * @note 设备或分配异常向上层传播，失败保留原状态。
             */
            void setup(const CsrMatrix<T, I>& matrix) {
                iteration::validateMatrix(matrix);
                const auto offsetBytes = emberfield::detail::checkedProduct(matrix.rowCount() + 1, sizeof(I));
                const auto valueBytes =
                    emberfield::detail::checkedProduct(matrix.nonZeroCount(), sizeof(I) + sizeof(T));
                if (valueBytes > options_.maxDeviceBytes_ || offsetBytes > options_.maxDeviceBytes_ - valueBytes) {
                    throw std::length_error("Block preconditioner snapshot exceeds device budget");
                }
                setupSnapshot(linalg::detail::freezeCanonical(matrix));
            }

            /*!
             * @brief 使用已有规范快照构造候选局部状态。
             *
             * @details 在快照设备上生成或验证连续行块。显式分界须从零开始，结束于矩阵阶数，
             * 每块占 1 到 128 行。核算规范快照占用后建立局部 CSR、逆对角和可选因子。
             * 候选准备成功后统一提交。传入的快照由新状态持有，其他组件可共享原来的只读快照。
             *
             * @param[in] snapshot 按值接收的规范快照，可从调用方现有快照共享或移动取得。
             * @pre 快照描述有限的非空 CSR 方阵，同一实例无并发访问。
             * @throws std::invalid_argument 形状、块分界、对角、对称性或局部主元检查失败。
             * @throws std::length_error 计量的设备预算或尺寸超限。
             * @throws CudaError 设备切换、分配或准备运算失败。
             */
            void setupSnapshot(linalg::detail::CanonicalCsrSnapshot<T, I> snapshot) {
                const auto& matrix = snapshot.matrix();
                iteration::validateMatrix(matrix);
                linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
                const auto n = matrix.rowCount();
                auto blocks = options_.blockOffsets_;
                if (blocks.empty()) {
                    blocks.push_back(0);
                    for (std::size_t i = 0; i < n;) {
                        i += std::min(options_.blockSize_, n - i);
                        blocks.push_back(i);
                    }
                }
                if (blocks.size() < 2 || blocks.front() != 0 || blocks.back() != n) {
                    throw std::invalid_argument("Block offsets must cover all rows");
                }
                for (std::size_t b = 1; b < blocks.size(); ++b) {
                    if (blocks[b] <= blocks[b - 1] || blocks[b] - blocks[b - 1] > 128) {
                        throw std::invalid_argument("Block rows must be in [1,128]");
                    }
                }
                // 共享快照路径也检查字节下界；完整候选与临时空间由设备计划继续检查。
                std::size_t bytes = emberfield::detail::checkedProduct(n + 1, sizeof(I));
                const auto add = emberfield::detail::checkedProduct(matrix.nonZeroCount(), sizeof(I) + sizeof(T));
                if (add > options_.maxDeviceBytes_ || bytes > options_.maxDeviceBytes_ - add) {
                    throw std::length_error("Block preconditioner snapshot exceeds device budget");
                }
                auto next = std::make_unique<State>(std::move(snapshot), blocks, options_);
                state_ = std::move(next);
            }

            /*!
             * @brief 将已准备的局部动作应用于给定输入。
             *
             * @details 每次从零计算各块，完成检查后覆盖目标向量。rhs 与 x 可以引用同一向量。
             * 同一矩阵的多次应用复用局部数据、因子和所有工作向量。
             *
             * @param[in] rhs 右端或待校正的残差。
             * @param[out] x 已分配的校正向量。
             * @pre 外部冲突访问结束。向量与矩阵同阶同设备，实例串行使用。
             * @throws std::logic_error 尚未准备。
             * @throws std::invalid_argument 向量尺寸或设备不匹配。
             * @throws std::runtime_error 输入或局部结果非有限。
             * @note 设备与传输异常由执行器向上层传播。
             */
            void apply(const Vector<T>& rhs, Vector<T>& x) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::LocalRelaxationResources::apply", NvtxColor::Magenta);
                if (!state_) {
                    throw std::logic_error("Block preconditioner requires setup");
                }
                state_->execution_.apply(rhs, x);
            }

        private:
            /**
             * @struct emberfield::iteration::LocalRelaxationResources::State
             * @brief 持有可共享的只读矩阵快照，以及该实例独占的局部执行计划。
             */
            struct State {
                linalg::detail::CanonicalCsrSnapshot<T, I> matrix_; //!< 来源独立拥有，只读共享语义。
                LocalBlockExecution<T> execution_; //!< 局部CSR、因子和工作区。

                /*!
                 * @brief 保存规范快照并在其设备上建立执行器。
                 * @param[in] matrix 按值接收的规范 CSR 快照。
                 * @param[in] blocks 仅在构造期间借用的已验证行分界。
                 * @param[in] o 已验证的局部动作和预算。
                 * @pre 当前 CUDA 设备与快照设备一致。
                 * @note 局部计划准备失败时清理候选成员，异常向上层传播。
                 */
                State(linalg::detail::CanonicalCsrSnapshot<T, I> matrix, std::span<const std::size_t> blocks,
                      const LocalRelaxationParameters<T>& o) :
                    matrix_(std::move(matrix)),
                    execution_(matrix_.matrix().rowCount(), matrix_.matrix().nonZeroCount(),
                               matrix_.matrix().rowOffsets().deviceData(),
                               matrix_.matrix().columnIndices().deviceData(), matrix_.matrix().deviceValues(),
                               sizeof(I) == 8, blocks, static_cast<preconditioner::detail::BlockAction>(o.method_),
                               o.omega_, o.localSweeps_, o.maxDeviceBytes_) {}
            };

            /*!
             * @brief 检查固定配置中与矩阵尺寸无关的约束。
             * @details SOR 接受正扫描数，SSOR 和 Cholesky 固定一次。Cholesky 权重固定为 1。
             * 自动块长取 1 至 128，显式分界要求 blockSize_ 保持默认 32。
             * @throws std::invalid_argument 动作、权重、扫描数、块长、分界选项或预算不合要求。
             */
            void validateOptions() const {
                const bool sor =
                    options_.method_ == LocalRelaxation::ForwardSor || options_.method_ == LocalRelaxation::BackwardSor;
                const bool chol = options_.method_ == LocalRelaxation::Cholesky;
                if ((!sor && !chol && options_.method_ != LocalRelaxation::Ssor) || !std::isfinite(options_.omega_) ||
                    options_.omega_ <= 0 || options_.omega_ >= 2 || options_.localSweeps_ < 1 ||
                    (!sor && options_.localSweeps_ != 1) || (chol && options_.omega_ != 1) || options_.blockSize_ < 1 ||
                    options_.blockSize_ > 128 || !options_.maxDeviceBytes_ ||
                    (!options_.blockOffsets_.empty() && options_.blockSize_ != 32)) {
                    throw std::invalid_argument("Invalid block preconditioner options");
                }
            }

            LocalRelaxationParameters<T> options_; //!< 固定配置副本。
            std::unique_ptr<State> state_; //!< 最近成功状态，空表示未就绪。
        };
    } // namespace iteration
} // namespace emberfield
