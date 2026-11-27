/**
 * @file include/Backend/Solver/Preconditioner/BlockRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 块间并行、每线程块内串行的GS/SOR/SGS/SSOR及Cholesky预条件子。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/LocalBlockExecution.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <cmath>

namespace emberfield {
    template <linalg::Scalar T, CsrIndex I>
    class BlockRelaxationSmoother;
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
    /**
     * @struct emberfield::BlockRelaxationOptions
     * @brief 保存分块、固定扫描及资源预算，默认使用一次完整SGS动作。
     * @tparam T 标量。
     * @code
     * BlockRelaxationOptions<double> o; o.blockSize_=16;
     * @endcode
     */
    template <linalg::Scalar T>
    struct BlockRelaxationOptions {
        LocalRelaxation method_{LocalRelaxation::Ssor}; //!< 固定局部动作。
        T omega_{1}; //!< SOR/SSOR松弛因子，有限且0<omega<2；Cholesky必须为1。
        int localSweeps_{1}; //!< SOR固定单向扫描次数；SSOR/Cholesky必须为1。
        std::size_t blockSize_{32}; //!< 连续分块行数1..128，末块可短。
        std::vector<std::size_t> blockOffsets_; //!< 可选连续分界；使用时blockSize必须保持默认32。
        std::size_t maxDeviceBytes_{536870912}; //!< 候选状态增量预算；旧状态并存及库内部临时资源不在硬上限内。
    };
    /**
     * @class emberfield::BlockRelaxation
     * @brief 用局部串行松弛或直接求解构造块Jacobi型近似逆，独占状态。
     * @tparam T 标量。
     * @tparam I CSR索引。
     * @details apply从零覆盖输出，固定线性，不读取其它块正在更新的值。SSOR要求完整输入数值对称、
     * 正对角且0<omega<2；其块动作SPD不代表完整A正定。Cholesky要求每块对称正定。
     * 单向SOR通常非对称，不适用于标准CG。setup成功后来源可修改/销毁；失败保留旧状态。
     * 支持rhs/x别名和全部内存策略；同实例不并发。apply复用设备资源，仅下载小状态。
     * @code
     * BlockRelaxation<double> p; p.setup(a); p.apply(r,z);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockRelaxation final : public Preconditioner<T, I> {
    public:
        /*!
         * @brief 保存并校验固定选项。
         * @param[in] options 配置。
         * @pre 合法枚举、正扫描数与预算、块行数1..128。
         * @note 无返回值。
         * @code
         * BlockRelaxation<double> p(options);
         * @endcode
         */
        explicit BlockRelaxation(BlockRelaxationOptions<T> options = {}) : options_(std::move(options)) {
            validateOptions();
        }
        /*!
         * @brief RAII释放，无参数无额外约束。
         * @note 无返回值。
         * @code
         * { BlockRelaxation<double> p; }
         * @endcode
         */
        ~BlockRelaxation() override = default;
        BlockRelaxation(const BlockRelaxation&) = delete; //!< 禁止复制可变执行状态。
        BlockRelaxation& operator=(const BlockRelaxation&) = delete; //!< 禁止复制赋值。
        /*!
         * @brief 转移状态。
         * @param[in] other 来源，随后未就绪。
         * @pre 无并发。
         * @note 无返回值。
         * @code
         * auto p2=std::move(p);
         * @endcode
         */
        BlockRelaxation(BlockRelaxation&& other) noexcept = default;
        /*!
         * @brief 转移赋值。
         * @param[in] other 来源。
         * @pre 无并发。
         * @return 当前对象。
         * @code
         * p2=std::move(p);
         * @endcode
         */
        BlockRelaxation& operator=(BlockRelaxation&& other) noexcept = default;
        /*!
         * @brief 事务性导入独立快照并建立设备局部计划。
         * @param[in] matrix 有限非空方阵。
         * @pre 对角有效，SSOR/Cholesky还满足相应对称约束。
         * @note 无返回值。
         * @throws std::invalid_argument 输入、分块或数值条件非法。
         * @throws std::length_error 索引/字节溢出或超预算。
         * @code
         * p.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxation::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            const auto offsetBytes = emberfield::detail::checkedProduct(matrix.rowCount() + 1, sizeof(I));
            const auto valueBytes = emberfield::detail::checkedProduct(matrix.nonZeroCount(), sizeof(I) + sizeof(T));
            if (valueBytes > options_.maxDeviceBytes_ || offsetBytes > options_.maxDeviceBytes_ - valueBytes) {
                throw std::length_error("Block preconditioner snapshot exceeds device budget");
            }
            setupSnapshot(linalg::detail::freezeCanonical(matrix));
        }

    private:
        friend class BlockRelaxationSmoother<T, I>;
        /*!
         * @brief 从内部只读共享快照建立候选状态。
         * @param[in] snapshot 独立规范快照。
         * @pre 已发布快照，非空方阵且有限。
         * @note 无返回值。
         * @code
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

    public:
        /*!
         * @brief 从零执行固定动作并覆盖输出。
         * @param[in] rhs 输入残差。
         * @param[out] x 输出，可别名。
         * @pre setup成功，尺寸设备匹配，输入有限。
         * @note 无返回值。
         * @throws std::logic_error 尚未setup。
         * @throws std::runtime_error 数值非有限。
         * @code
         * p.apply(r,z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxation::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Block preconditioner requires setup");
            }
            state_->execution_.apply(rhs, x);
        }

    private:
        /**
         * @struct emberfield::BlockRelaxation::State
         * @brief 组合不可变来源与独占执行器。
         * @code
         * State state(frozen,blocks,options);
         * @endcode
         */
        struct State {
            linalg::detail::CanonicalCsrSnapshot<T, I> matrix_; //!< 来源独立拥有，只读共享语义。
            preconditioner::detail::LocalBlockExecution<T> execution_; //!< 局部CSR、因子和工作区。
            /*!
             * @brief 接管快照并建立执行资源。
             * @param[in] matrix 快照。
             * @param[in] blocks 分界。
             * @param[in] o 配置。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code
             * State state(frozen,b,o);
             * @endcode
             */
            State(linalg::detail::CanonicalCsrSnapshot<T, I> matrix, std::span<const std::size_t> blocks,
                  const BlockRelaxationOptions<T>& o) :
                matrix_(std::move(matrix)),
                execution_(matrix_.matrix().rowCount(), matrix_.matrix().nonZeroCount(),
                           matrix_.matrix().rowOffsets().deviceData(), matrix_.matrix().columnIndices().deviceData(),
                           matrix_.matrix().deviceValues(), sizeof(I) == 8, blocks,
                           static_cast<preconditioner::detail::BlockAction>(o.method_), o.omega_, o.localSweeps_,
                           o.maxDeviceBytes_) {}
        };
        /*!
         * @brief 校验不依赖矩阵的配置，无参数。
         * @pre 无。
         * @note 无返回值。
         * @code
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
        BlockRelaxationOptions<T> options_; //!< 固定配置副本。
        std::unique_ptr<State> state_; //!< 最近成功状态，空表示未就绪。
    };
} // namespace emberfield
