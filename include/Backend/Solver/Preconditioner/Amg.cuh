/**
 * @file include/Backend/Solver/Preconditioner/Amg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 GPU 聚合型代数多重网格预条件子。
 *
 * @details setup 在规范化矩阵上依次建立强图、聚合、Galerkin 粗层和粗求解状态。每层保存数值上下文和可选前后平滑器，apply
 * 用 Core 执行 V、W 或 F 循环。
 *
 * 配置和层统计可用于区分尺寸目标、层数上限与无法继续粗化。新候选整体成功后才替换活跃层次，移动对象转移整套资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Smoother/Jacobi.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/AmgHierarchy.cuh>
#include <Core/Algorithms/Solver/MultigridCycle.cuh>
#include <Core/DataStructure/Solver/AmgCycle.cuh>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace emberfield {
    /**
     * @struct emberfield::AmgPreOptions
     * @brief 配置 YHAMG-GPU 原生聚合层次和循环。
     * @code{.cpp}
     * AmgPreOptions<double> o;
     * o.cycle_ = AmgCycle::W;
     * @endcode
     */
    template <linalg::Scalar T>
    struct AmgPreOptions {
        int maxLevels_{20}; //!< 最大层数，1..20。
        int coarseRows_{64}; //!< 目标粗阶数，1..64。
        int matchingRounds_{8}; //!< 每阶段同步匹配轮数，1..8。
        bool preSmooth_{true}; //!< 是否启用细层前平滑。
        bool postSmooth_{true}; //!< 是否启用细层后平滑。
        T strengthThreshold_{T(0.25)}; //!< 相对行最大非对角阈值。
        bool absorbSingletons_{true}; //!< 两轮单点吸收。
        bool compactSortKeys_{false}; //!< 使用紧凑坐标键。
        AmgCycle cycle_{AmgCycle::V}; //!< 循环类型。
    };
    /**
     * @struct emberfield::AmgLevelStatistics
     * @brief 每层规模和聚合统计。
     * @code{.cpp}
     * auto n = amg.levelStatistics()[0].rows_;
     * @endcode
     */
    struct AmgLevelStatistics {
        std::size_t rows_{}, //!< 本层矩阵行数。
            nonzeros_{}; //!< 本层矩阵的结构非零元数。
        std::array<int, 4> aggregateSizes_{}; //!< 一到四成员聚合数。
    };
    /**
     * @class emberfield::Amg
     * @brief 组合独立 GPU 运算的非平滑聚合 AMG 预条件子。
     * @tparam T float/double。
     * @tparam I 32/64 位索引。
     * @par 算法与组件
     * 使用用户非公开 YHAMG-GPU 原生路径：GPU 双向强图、两阶段同步互选匹配与图收缩、
     * 两轮单点吸收、分片常数 P、直接归并 Ac=P^T*A*P。每聚合最多四点，粗矩阵非零数
     * 不增加。不使用平滑延拓、截断、SpGEMM 或 cuSOLVER。AMG 源文件内的独立运算负责
     * setup、传输、粗解与循环调度；内部类型不会通过安装头文件公开。Amg 组合这些元件与
     * 每层独立 Smoother，不继承存储类型。
     * @par 粗层和停止
     * 所有层验证有限数值、非零对角和有限倒数。目标阶数、最大层数、空强图或不能收缩
     * 均可终止。粗层 <=64 阶使用 GPU 部分主元 LU，阈值与参考一致；奇异 LU 或较大
     * 终止层执行工厂提供的回退动作，默认使用八次 Jacobi。
     * @par 循环与初值
     * V 单次误差递归；W 对同一粗右端迭代两次且第二次保留第一次解；F 先限制原右端
     * 递归生成初值、延拓覆盖、再作 V 修正，与参考 F 语义一致。apply 从零开始，允许
     * rhs/x 别名，保持输出策略和地址。使用固定线性平滑和粗层回退时，固定层次上的循环构成线性近似逆动作。
     * @par 生命周期与执行
     * setup 完整构建临时状态，成功才替换，失败保留旧状态。apply 复用缓存，不可并发。
     * 原生 setup 使用 double/int；float/宽索引在 GPU 边界转换，结构受 int32 容量限制。
     * 迭代计算使用 T/I。融合内核与 CUDA Graph 未绑定到组件，因此不承诺参考原版性能；
     * 此处保留完整数值阶段，并用解耦运算支持三种调度。
     * @par 使用示例
     * @code{.cpp}
     * // matrix 使用与 rhs、correction 相同的设备。correction 已按行数分配。
     * AmgPreOptions<double> options;
     * options.cycle_ = AmgCycle::F;
     * Amg<double> preconditioner(options);
     *
     * preconditioner.setup(matrix);
     * preconditioner.apply(rhs, correction);
     * const auto& levels = preconditioner.levelStatistics();
     * // 可在重新 setup 前读取层规模，correction 可用于外层迭代。
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Amg final : public Preconditioner<T, I> {
    public:
        using SmootherFactory = std::function<std::unique_ptr<Smoother<T, I>>()>; //!< 独立组件工厂。
        /**
         * @struct SmootherFactories
         * @brief 分别指定三个阶段的平滑器构造方式。
         * @details 每次调用必须返回新的实例，允许各阶段使用不同组件或参数。
         * 空工厂使用该阶段的默认 Jacobi。粗层工厂在直接求解不可用时才调用。
         */
        struct SmootherFactories {
            SmootherFactory pre_; //!< 前平滑工厂。
            SmootherFactory post_; //!< 后平滑工厂。
            SmootherFactory coarse_; //!< 粗层回退工厂。
        };

        /*!
         * @brief 保存 AMG 阶段配置与独立的组件工厂。
         * @param[in] options 配置。
         * @param[in] factories 为各阶段独立创建平滑器。
         * @pre 配置合法。外层算法若要求固定线性或对称正定，调用方须据此选择平滑与粗层回退。
         * @note 无返回值。
         * @details 前后平滑分别在阶段开启时创建。粗层直接求解不可用时创建粗层回退。
         * 默认 Jacobi 在前后阶段各扫一次，粗层扫八次。权重和扫描数属于平滑器配置。
         * @code{.cpp}
         * Amg<double> amg(options);
         * @endcode
         */
        explicit Amg(AmgPreOptions<T> options = {}, SmootherFactories factories = {}) :
            options_(options), customCoarse_(static_cast<bool>(factories.coarse_)), factories_(std::move(factories)) {
            if (options.maxLevels_ < 1 || options.maxLevels_ > 20 || options.coarseRows_ < 1 ||
                options.coarseRows_ > 64 || options.matchingRounds_ < 1 || options.matchingRounds_ > 8 ||
                !std::isfinite(options.strengthThreshold_) || options.strengthThreshold_ < 0 ||
                options.strengthThreshold_ > 1 ||
                (options.cycle_ != AmgCycle::V && options.cycle_ != AmgCycle::W && options.cycle_ != AmgCycle::F)) {
                throw std::invalid_argument("Invalid AMG options");
            }
            if (!factories_.pre_) {
                factories_.pre_ = [] { return std::make_unique<Jacobi<T, I>>(JacobiSmrOptions<T>{1, T(0.75)}); };
            }
            if (!factories_.post_) {
                factories_.post_ = [] { return std::make_unique<Jacobi<T, I>>(JacobiSmrOptions<T>{1, T(0.75)}); };
            }
            if (!factories_.coarse_) {
                factories_.coarse_ = [] { return std::make_unique<Jacobi<T, I>>(JacobiSmrOptions<T>{8, T(0.75)}); };
            }
        }
        /** @brief 将同一工厂用于前后平滑，沿用默认粗层回退。 */
        Amg(AmgPreOptions<T> options, SmootherFactory factory) : Amg(options, {factory, std::move(factory), {}}) {}
        /*!
         * @brief 释放层次及 GPU 缓存，无参数、无返回值。
         * @pre 无并发访问。
         * @code{.cpp}
         * {
         *     Amg<double> amg;
         * }
         * @endcode
         */
        ~Amg() override = default;
        Amg(const Amg&) = delete; //!< 独占层次不可复制。
        Amg& operator=(const Amg&) = delete; //!< 独占层次不可复制。
        /*!
         * @brief 转移层次所有权。
         * @param[in] other 来源。
         * @pre 无并发访问。
         * @note 无返回值。
         * @code{.cpp}
         * Amg<double> moved(std::move(amg));
         * @endcode
         */
        Amg(Amg&& other) noexcept = default;
        /*!
         * @brief 转移层次所有权。
         * @param[in] other 来源。
         * @pre 无并发访问。
         * @return 当前对象。
         * @code{.cpp}
         * moved = std::move(amg);
         * @endcode
         */
        Amg& operator=(Amg&& other) noexcept = default;
        /*!
         * @brief 建立并以成功候选替换整套 GPU 聚合层次。
         *
         * @details
         * 先在矩阵所属设备复制并转换 CSR，建立规范的 double
         * 粗化输入。每层重用聚合工作区，核对当前层对角和强度数据，在必要时准备独立前后平滑器；
         * 达到粗阶数、层数预算或无有效收缩时停止。
         *
         * 可直接 LU
         * 时在设备建立粗因子，其余情形准备配置指定的粗层回退。整个候选包含层次、统计和循环时需要的缓存，全部成功后才替换原状态。因此
         * setup 抛出异常后仍可按旧矩阵契约使用之前成功的状态。
         * @param[in] matrix 输入方阵。
         * @pre 非空有限，各层对角有效，原生图容量可表示。
         * @note 本函数无返回值。
         * @throws std::invalid_argument 非法数值、对角或空工厂。
         * @throws std::length_error 原生图容量不足。
         *
         * @code{.cpp}
         * amg.setup(matrix);
         * const auto levels = amg.levelCount();
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::setup", emberfield::NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>();
            algorithms::multigrid::AggregationWorkspace workspace(options_.compactSortKeys_);
            auto global = matrix;
            global.changeMemoryType(GlobalMemory{});
            auto native = algorithms::multigrid::canonicalize(algorithms::multigrid::toNativeMatrix(global), workspace);
            for (int depth = 0;; ++depth) {
                EMBERFIELD_NVTX_SCOPE("emberfield::Amg::setup/level");
                algorithms::multigrid::validateLevel(native, workspace);
                auto typed = algorithms::multigrid::fromNativeMatrix<T, I>(native);
                // 迭代精度下也须存在有限倒数，防止 double 转 float 产生非法对角。
                (void)linalg::inverseDiagonal(typed);
                auto level = std::make_unique<Level>(typed);
                next->statistics_.push_back({native.rowCount(), native.nonZeroCount(), {}});
                auto step = algorithms::multigrid::coarsenLevel(
                    native, depth, options_.maxLevels_, options_.coarseRows_, double(options_.strengthThreshold_),
                    options_.matchingRounds_, options_.absorbSingletons_, workspace);
                if (step.stop_ != algorithms::multigrid::CoarseningStop::None) {
                    next->stopReason_ = algorithms::multigrid::stopReason(step.stop_);
                    next->levels_.push_back(std::move(level));
                    break;
                }
                next->statistics_.back().aggregateSizes_ = step.transfer_.histogram_;
                level->transfer_ =
                    std::make_unique<algorithms::multigrid::AggregateTransfer>(std::move(step.transfer_));
                if (options_.preSmooth_) {
                    level->pre_ = makeSmoother(typed, factories_.pre_);
                }
                if (options_.postSmooth_) {
                    level->post_ = makeSmoother(typed, factories_.post_);
                }
                next->levels_.push_back(std::move(level));
                native = std::move(step.coarse_);
            }
            if (native.rowCount() <= 64) {
                next->factor_ = algorithms::multigrid::factorCoarse(native);
            }
            if (next->factor_.factored_) {
                next->coarseSolver_ = "pivoted GPU LU";
            }
            else {
                next->coarseSolver_ = next->factor_.singular_ ? "Jacobi (singular LU)" : "Jacobi (coarsening stopped)";
                if (customCoarse_) {
                    next->coarseSolver_ = "configured smoother";
                }
                next->fallback_ = makeSmoother(next->levels_.back()->context_.matrix(), factories_.coarse_);
            }
            next->visits_.resize(next->levels_.size());
            state_ = std::move(next);
        }
        /*!
         * @brief 从零初值应用一次固定 V、W 或 F 多重网格循环。
         *
         * @details
         * 验证向量与首层状态相容，保存输入右端并将循环访问计数清零。算法通过独立层运算执行平滑、限制、粗求解和延拓，循环类型决定粗层重复访问次序。
         *
         * 返回前把首层解复制到调用者的向量，保留目标存储，输入与输出可别名。统计记录本次实际访问数；发生异常时统计与工作区可能已修改。
         * @param[in] rhs 右端。
         * @param[out] x 输出，可与 rhs 别名。
         * @pre setup 成功，尺寸设备匹配，支持全部内存策略。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * amg.apply(b, z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("AMG requires setup");
            }
            auto& first = *state_->levels_.front();
            iteration::validateVectors(first.x_.size(), first.x_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(first.x_.deviceId());
            first.rhs_.copyDataFrom(rhs);
            std::fill(state_->visits_.begin(), state_->visits_.end(), 0);
            CycleAdapter adapter{*state_};
            algorithms::multigrid::executeCycle(options_.cycle_, 0, adapter, true);
            x.copyDataFrom(first.x_);
        }
        /*!
         * @brief 查询层数，无参数、无约束。
         * @return 层数。
         * @code{.cpp}
         * amg.levelCount();
         * @endcode
         */
        std::size_t levelCount() const noexcept { return state_ ? state_->levels_.size() : 0; }
        /*!
         * @brief 查询层统计，无参数。
         * @pre setup 成功。
         * @return 只读统计。
         * @code{.cpp}
         * amg.levelStatistics();
         * @endcode
         */
        const std::vector<AmgLevelStatistics>& levelStatistics() const { return state().statistics_; }
        /*!
         * @brief 查询停止原因，无参数。
         * @pre setup 成功。
         * @return 描述。
         * @code{.cpp}
         * amg.stopReason();
         * @endcode
         */
        const std::string& stopReason() const { return state().stopReason_; }
        /*!
         * @brief 查询粗层路径，无参数。
         * @pre setup 成功。
         * @return 描述。
         * @code{.cpp}
         * amg.coarseSolver();
         * @endcode
         */
        const std::string& coarseSolver() const { return state().coarseSolver_; }
        /*!
         * @brief 查询最近 apply 的每层访问数，无参数。
         * @pre setup 成功。
         * @return 计数。
         * @code{.cpp}
         * amg.lastCycleVisits();
         * @endcode
         */
        const std::vector<std::size_t>& lastCycleVisits() const { return state().visits_; }

    private:
        /**
         * @struct emberfield::Amg::Level
         * @brief 保存单层矩阵、平滑器和细粗传输资源。
         *
         * @details
         * 层拥有已绑定系数的迭代上下文以及 rhs、x 和 residual
         * 所需的工作向量。对于可继续粗化的层，独立前后平滑器与到下层的传输表随层持有。
         *
         * 多个循环顺序复用同一层数据。循环适配器按当前访问顺序更新向量，层本身不决定 V、W 或 F 的调度。
         */
        struct Level {
            linalg::IterationContext<T, I> context_; //!< 本层矩阵运算。
            Vector<T> rhs_, //!< 本层右端项。
                x_, //!< 本层近似解。
                residual_; //!< 本层残差工作向量。
            std::unique_ptr<Smoother<T, I>> pre_, //!< 前平滑器。
                post_; //!< 后平滑器。
            std::unique_ptr<algorithms::multigrid::AggregateTransfer> transfer_; //!< 到下一层的传输。
            /*!
             * @brief 分配层缓存。
             * @param[in] a 矩阵。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * Level l(a);
             * @endcode
             */
            explicit Level(const CsrMatrix<T, I>& a) :
                context_(a), rhs_(a.rowCount()), x_(a.rowCount()), residual_(a.rowCount()) {}
        };
        /**
         * @struct emberfield::Amg::State
         * @brief 保存整套可应用的多重网格层次。
         *
         * @details
         * 候选在 setup 中积累从细到粗的层对象、层统计、终止原因和粗求解资源。粗层可拥有已分解的 LU，或在需要时使用固定
         * 粗层备选平滑器。
         *
         * 只有候选全部成功才替换对象内的活跃状态，保证失败后的旧层仍能按原矩阵处理。apply
         * 复用各层工作数组并重新填写访问次数。
         */
        struct State {
            std::vector<std::unique_ptr<Level>> levels_; //!< 从细到粗层次。
            std::vector<AmgLevelStatistics> statistics_; //!< 层规模与聚合统计。
            std::vector<std::size_t> visits_; //!< 最近循环访问数。
            algorithms::multigrid::CoarseFactor factor_; //!< GPU 粗层因子。
            std::unique_ptr<Smoother<T, I>> fallback_; //!< 粗层回退动作。
            std::string stopReason_, //!< 停止构造层次的原因。
                coarseSolver_; //!< 最粗层所用求解路径。
        };
        /**
         * @struct emberfield::Amg::CycleAdapter
         * @brief 把 Core 多重网格调度连接到具体层资源。
         *
         * @details
         * 适配器借用活跃层次，按调度的层号执行清零、前后平滑、粗解、残差限制及延拓。适配器还记录各层的实际访问数。
         *
         * 适配器不会夺取矩阵或多重网格状态所有权，其生命周期覆盖单次
         * apply。外部由预条件接口选择循环并把最后首层解写回。
         *
         * @par 使用示例
         *
         * @code{.cpp}
         * CycleAdapter adapter{*state_};
         * executeCycle(options_.cycle_, 0, adapter, true);
         * @endcode
         */
        struct CycleAdapter {
            State& state_; //!< apply 期间的有效状态。
            /*!
             * @brief 判定粗层。
             * @param[in] d 层号。
             * @pre 层号有效。
             * @return 是否最粗层。
             * @code{.cpp}
             * adapter.isCoarsest(0);
             * @endcode
             */
            bool isCoarsest(std::size_t d) const { return d + 1 == state_.levels_.size(); }
            /*!
             * @brief 记录访问。
             * @param[in] d 层号。
             * @pre 层号有效。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.begin(0);
             * @endcode
             */
            void begin(std::size_t d) { ++state_.visits_[d]; }
            /*!
             * @brief 清零初值。
             * @param[in] d 层号。
             * @pre 层号有效。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.clear(0);
             * @endcode
             */
            void clear(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::clear",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                l.context_.clear(l.x_);
            }
            /*!
             * @brief 调用独立粗层 LU 或从当前值执行配置的回退平滑。
             * @param[in] d 最粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.coarseSolve(d);
             * @endcode
             */
            void coarseSolve(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::coarseSolve",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                if (state_.factor_.factored_) {
                    algorithms::multigrid::solveCoarse(state_.factor_, l.rhs_, l.x_);
                }
                else {
                    state_.fallback_->apply(l.rhs_, l.x_);
                }
            }
            /*!
             * @brief 前平滑。
             * @param[in] d 非粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.preSmooth(0);
             * @endcode
             */
            void preSmooth(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::preSmooth",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                if (l.pre_) {
                    l.pre_->apply(l.rhs_, l.x_);
                }
            }
            /*!
             * @brief 后平滑。
             * @param[in] d 非粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.postSmooth(0);
             * @endcode
             */
            void postSmooth(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::postSmooth",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                if (l.post_) {
                    l.post_->apply(l.rhs_, l.x_);
                }
            }
            /*!
             * @brief F 嵌套初值所需的原右端限制。
             * @param[in] d 非粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.restrictRhs(0);
             * @endcode
             */
            void restrictRhs(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictRhs",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                algorithms::multigrid::restrictAggregates(*l.transfer_, l.rhs_, state_.levels_[d + 1]->rhs_);
            }
            /*!
             * @brief 分别调用残差和限制，构造粗层误差右端。
             * @param[in] d 非粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.restrictResidual(0);
             * @endcode
             */
            void restrictResidual(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictResidual",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                l.context_.residual(l.rhs_, l.x_, l.residual_);
                algorithms::multigrid::restrictAggregates(*l.transfer_, l.residual_, state_.levels_[d + 1]->rhs_);
            }
            /*!
             * @brief 延拓累加粗解，F 覆盖初值前由调度器先清零。
             * @param[in] d 非粗层。
             * @pre 状态完整。
             * @note 无返回值。
             * @code{.cpp}
             * adapter.prolong(0);
             * @endcode
             */
            void prolong(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::prolong",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                algorithms::multigrid::prolongAggregates(*l.transfer_, state_.levels_[d + 1]->x_, l.x_);
            }
        };
        /*!
         * @brief 创建并建立平滑器。
         * @param[in] a 矩阵。
         * @param[in] factory 对应阶段的自定义工厂。
         * @pre 当前设备正确。
         * @return 独立组件。
         * @code{.cpp}
         * auto s = makeSmoother(a, factories_.pre_);
         * @endcode
         */
        std::unique_ptr<Smoother<T, I>> makeSmoother(const CsrMatrix<T, I>& a, const SmootherFactory& factory) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::makeSmoother", emberfield::NvtxColor::Magenta);
            auto smoother = factory();
            if (!smoother) {
                throw std::invalid_argument("AMG smoother factory returned null");
            }
            smoother->setup(a);
            return smoother;
        }
        /*!
         * @brief 获取已建立状态，无参数。
         * @pre setup 成功。
         * @return 状态。
         * @code{.cpp}
         * state();
         * @endcode
         */
        const State& state() const {
            if (!state_) {
                throw std::logic_error("AMG requires setup");
            }
            return *state_;
        }
        AmgPreOptions<T> options_; //!< 固定配置。
        bool customCoarse_; //!< 粗层工厂是否由调用方指定，用于报告所用路径。
        SmootherFactories factories_; //!< 可注入平滑器工厂。
        std::unique_ptr<State> state_; //!< 最近成功状态。
    };
    template <linalg::Scalar T>
    using AmgOptions = AmgPreOptions<T>; //!< 兼容原有 AMG 配置名。
} // namespace emberfield
