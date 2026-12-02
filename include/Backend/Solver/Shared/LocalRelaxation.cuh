/**
 * @file include/Backend/Solver/Shared/LocalRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理分块平滑和预条件校正共用的局部设备资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Backend/Solver/Shared/LocalBlockExecution.cuh>
#include <cmath>

namespace emberfield {
    /**
     * @enum LocalRelaxation
     * @brief 选择每个局部块执行的固定线性动作。
     * @details 松弛因子为 1 时，SOR 和 SSOR 分别对应 GS 和 SGS。
     */
    enum class LocalRelaxation {
        ForwardSor, //!< 按块内行号正向执行 SOR。
        BackwardSor, //!< 按块内行号反向执行 SOR。
        Ssor, //!< 组合前后扫描的对称 SOR 动作。
        Cholesky //!< 使用局部 Cholesky 因子进行三角求解。
    };
    namespace iteration {
        /**
         * @struct emberfield::iteration::LocalRelaxationParameters
         * @brief 保存分块、固定扫描及资源预算，默认使用一次完整SGS动作。
         * @tparam T 标量。
         * @code{.cpp}
         * LocalRelaxationParameters<double> o;
         * o.blockSize_ = 16;
         * @endcode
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
         * @brief 拥有规范化局部计划和可复用校正工作区。
         * @details 同一资源类型供多个角色实例各自持有。setupSnapshot 成功前保留旧计划，
         * apply 仅借用右端并覆盖校正向量。局部递推由 Core 提供。
         * @tparam T 实数精度。
         * @tparam I CSR 索引类型。
         */
        template <linalg::Scalar T, CsrIndex I>
        class LocalRelaxationResources {
        public:
            /** @brief 保存并验证局部参数。 @param[in] options 局部执行配置。 */
            explicit LocalRelaxationResources(LocalRelaxationParameters<T> options) : options_(std::move(options)) {
                validateOptions();
            }

            /** @brief 检查字节预算并冻结输入矩阵。 @param[in] matrix 非空方阵。 */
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
             * @brief 借用已有只读快照重新准备局部块状态。
             *
             * @details
             * 根据快照阶数产生默认块边界或验证自定义划分，检查其完整覆盖所有行且每块大小可由设备动作处理。随后传递固定扫描和预算，建立包含局部矩阵与执行器的候选。
             *
             * 此入口适合分块平滑器和完整残差上下文共享同一规范
             * CSR。共享矩阵与单独的局部工作区各有生命周期，应用此块动作与其他共享消费者不应并发写同一状态。
             * @param[in] snapshot 独立规范快照。
             * @pre 已发布快照，非空方阵且有限。
             * @note 本函数无返回值。
             *
             * @code{.cpp}
             * setupSnapshot(frozen);
             * @endcode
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
             * @brief 用固定的局部块动作从右端生成预条件向量。
             *
             * @details
             * 从当前准备状态取得块内数据和设备资源。各块从零开始执行所配置的正扫、反扫、对称松弛或因子求解；块外项由调用者的全局迭代处理。
             *
             * 内部输入及解使用独立缓存，所以外部 rhs 和 x 可引用同一对象。设备结果通过有限性检查后才复制回
             * x，输出策略和逻辑长度由调用方保持。
             * @param[in] rhs 输入残差。
             * @param[out] x 输出，可别名。
             * @pre setup成功，尺寸设备匹配，输入有限。
             * @note 本函数无返回值。
             * @throws std::logic_error 尚未setup。
             * @throws std::runtime_error 数值非有限。
             *
             * @code{.cpp}
             * p.apply(r, z);
             * @endcode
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
             * @brief 组合不可变来源与独占执行器。
             * @code{.cpp}
             * State state(frozen, blocks, options);
             * @endcode
             */
            struct State {
                linalg::detail::CanonicalCsrSnapshot<T, I> matrix_; //!< 来源独立拥有，只读共享语义。
                LocalBlockExecution<T> execution_; //!< 局部CSR、因子和工作区。
                /*!
                 * @brief 接管快照并建立执行资源。
                 * @param[in] matrix 快照。
                 * @param[in] blocks 分界。
                 * @param[in] o 配置。
                 * @pre 当前设备正确。
                 * @note 无返回值。
                 * @code{.cpp}
                 * State state(frozen, b, o);
                 * @endcode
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
             * @brief 校验不依赖矩阵的配置，无参数。
             * @pre 无。
             * @note 无返回值。
             * @code{.cpp}
             * validateOptions();
             * @endcode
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
