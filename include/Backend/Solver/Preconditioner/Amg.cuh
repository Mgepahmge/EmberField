/**
 * @file include/Backend/Solver/Preconditioner/Amg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 GPU 聚合型代数多重网格预条件子。
 *
 * @details Backend 入口 Amg 管理层矩阵快照、各阶段平滑器、细粗传输表和粗层求解资源。
 * setup 将单层粗化交给 Core，逐层组织结果并在准备完成后发布整套状态。
 * apply 借出层操作给 Core 的 V、W 或 F 循环，将首层校正写回调用方。
 *
 * AmgPreOptions 控制层次与循环。SmootherFactories 分别提供前平滑、后平滑与粗层回退的组件，
 * 各组件的配置由相应工厂持有。AmgLevelStatistics 描述已准备的层次，可与循环访问计数一同用于诊断。
 *
 * @see emberfield::Amg
 * @see emberfield::algorithms::multigrid::coarsenLevel
 * @see emberfield::algorithms::multigrid::executeCycle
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
     * @brief 保存 AMG 的粗化策略、循环类型和细层平滑开关。
     *
     * @details 层号从零开始，maxLevels_ 包含输入矩阵所在的首层。粗层尺寸是停止粗化的目标，
     * 实际末层也可能因空强图或无有效收缩而大于该值。前后平滑开关只控制相应阶段是否启用，
     * 扫描次数和权重由该阶段的平滑器配置提供。
     *
     * @tparam T 保存强连接阈值的实数类型，支持 float 和 double。
     * @see emberfield::Amg
     */
    template <linalg::Scalar T>
    struct AmgPreOptions {
        int maxLevels_{20}; //!< 层数上限，取 1 至 20，包含首层。
        int coarseRows_{64}; //!< 停止粗化的目标阶数，取 1 至 64。
        int matchingRounds_{8}; //!< 每个匹配阶段的同步轮数，取 1 至 8。
        bool preSmooth_{true}; //!< 是否启用细层前平滑。
        bool postSmooth_{true}; //!< 是否启用细层后平滑。
        T strengthThreshold_{T(0.25)}; //!< 相对于行内最大非对角绝对值的有限阈值，取 [0, 1]。
        bool absorbSingletons_{true}; //!< 两轮单点吸收。
        bool compactSortKeys_{false}; //!< 使用紧凑坐标键。
        AmgCycle cycle_{AmgCycle::V}; //!< 循环类型。
    };
    /**
     * @struct emberfield::AmgLevelStatistics
     * @brief 记录已准备层矩阵的规模及其向下一层粗化的聚合分布。
     *
     * @details 统计按层号从细到粗排列。aggregateSizes_[k-1] 表示含 k 个细点的聚合个数。
     * 终止层的直方图各项为零，即使形成过未能缩小规模的候选聚合。
     * nonzeros_ 统计 CSR 存储条目，包含仍保留在模式中的显式零。
     *
     * @see emberfield::Amg::levelStatistics
     */
    struct AmgLevelStatistics {
        std::size_t rows_{}, //!< 本层矩阵行数。
            nonzeros_{}; //!< 本层矩阵的结构非零元数。
        std::array<int, 4> aggregateSizes_{}; //!< 一到四成员聚合数。
    };
    /**
     * @class emberfield::Amg
     * @brief 构建并复用 GPU 聚合层次，为外层迭代提供多重网格校正。
     *
     * @details 每次 apply 将给定右端映射为首层校正。Backend 保存层次和设备资源，
     * Core 根据配置组织一次 V、W 或 F 循环。实例可独立应用，也可经 Preconditioner 接口
     * 交给外层求解器，由外层求解器在准备系数矩阵时调用 setup。
     *
     * @par 输入矩阵与数值契约
     * 输入须为非空有限 CSR 方阵。粗化使用 double 系数和 32 位索引，原矩阵的行数须小于
     * INT_MAX，存储条目数须至多为 INT_MAX / 2。各层须有非零对角，并在粗化精度和
     * 应用精度中均具有有限的倒数。使用 PCG 时，调用方还须保证整个预条件动作固定、线性
     * 且对称正定。固定预算的 Krylov 平滑可能随右端改变系数，应按实际组合判断适用性。
     *
     * @par 准备、应用与复用
     * 1. 构造时保存 AMG 配置与工厂。启用的细层阶段各自取得独立的平滑器实例。
     * 2. setup 在矩阵设备上从首层逐次粗化。每层保存矩阵上下文与工作向量，有下一层时再保存
     *    传输表及启用的平滑器。末层不超过 64 行时尝试部分主元 LU，无法取得可用因子时启用回退工厂。
     * 3. apply 保存右端，从零开始运行配置的循环，再把校正复制到调用方的输出向量。
     *    对同一系数矩阵的后续右端可复用已准备的资源。系数或稀疏结构改变后须重新 setup。
     *
     * @par 所有权与失败边界
     * 各层持有独立的矩阵和工作状态。成功准备后可释放原矩阵。实例禁止复制，移动时转移层次和工厂。
     * 重新准备的候选与旧层次可同时占用显存。候选准备失败时，上一成功层次仍可服务原矩阵。
     * apply 中途失败可能留下部分工作向量及访问统计。调用方须串行使用同一实例，并在引用的层统计失效前读取或复制。
     *
     * @tparam T 应用阶段矩阵和向量的实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型，须满足 CsrIndex。内部粗化仍遵守 32 位容量限制。
     *
     * @par 使用示例
     * matrix 是满足上述契约的 CSR 方阵。rhs 与 correction 已在矩阵设备上分配，长度等于矩阵行数。
     * 示例配置独立的分阶段平滑器，再经抽象预条件接口准备和应用。
     * @code{.cpp}
     * const emberfield::JacobiSmrOptions<double> preOptions{1, 0.75};
     * const emberfield::JacobiSmrOptions<double> postOptions{2, 0.75};
     *
     * emberfield::Amg<double>::SmootherFactories factories;
     * factories.pre_ = [preOptions] {
     *     return std::make_unique<emberfield::Jacobi<double>>(preOptions);
     * };
     * factories.post_ = [postOptions] {
     *     return std::make_unique<emberfield::Jacobi<double>>(postOptions);
     * };
     *
     * emberfield::AmgPreOptions<double> options;
     * options.cycle_ = emberfield::AmgCycle::W;
     * auto amg = std::make_unique<emberfield::Amg<double>>(options, std::move(factories));
     * const auto& hierarchy = *amg;
     * std::unique_ptr<emberfield::Preconditioner<double>> action = std::move(amg);
     * action->setup(matrix);
     * action->apply(rhs, correction);
     *
     * const auto layers = hierarchy.levelCount();
     * const auto visits = hierarchy.lastCycleVisits();
     * // correction 可供外层迭代使用。visits 是本次应用的统计副本。
     * @endcode
     *
     * @see emberfield::Preconditioner
     * @see emberfield::AmgPreOptions
     * @see emberfield::algorithms::multigrid::executeCycle
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Amg final : public Preconditioner<T, I> {
    public:
        using SmootherFactory = std::function<std::unique_ptr<Smoother<T, I>>()>; //!< 独立组件工厂。
        /**
         * @struct emberfield::Amg::SmootherFactories
         * @brief 保存三种平滑阶段各自的组件工厂。
         *
         * @details AMG 为每个启用的细层阶段调用对应工厂，为末层回退最多调用一次粗层工厂。
         * 每次调用须返回尚未绑定层矩阵的独占平滑器，由 AMG 在所属设备调用 setup。
         * 空工厂选用该阶段的默认 Jacobi。工厂若捕获外部引用，被借用对象须覆盖以后所有需要该工厂的 setup。
         *
         * @par 使用示例
         * 按值捕获配置可使工厂在原配置变量离开作用域后继续使用。下面只定制前平滑。
         * @code{.cpp}
         * const emberfield::JacobiSmrOptions<double> smoothing{2, 0.7};
         * emberfield::Amg<double>::SmootherFactories factories;
         * factories.pre_ = [smoothing] {
         *     return std::make_unique<emberfield::Jacobi<double>>(smoothing);
         * };
         * emberfield::Amg<double> action({}, std::move(factories));
         * action.setup(matrix);
         * action.apply(rhs, correction);
         * @endcode
         */
        struct SmootherFactories {
            SmootherFactory pre_; //!< 前平滑工厂。
            SmootherFactory post_; //!< 后平滑工厂。
            SmootherFactory coarse_; //!< 粗层回退工厂。
        };

        /*!
         * @brief 保存 AMG 选项和各阶段的平滑器工厂。
         *
         * @details 构造阶段检查层数、粗层目标、匹配轮数、强连接阈值与循环枚举。
         * 空的前后工厂分别补为一次 Jacobi 扫描，空的粗层回退工厂补为八次 Jacobi 扫描，
         * 三者的默认权重均为 0.75。此时只选择构造方式，矩阵资源在 setup 中创建。
         *
         * @param[in] options AMG 层次构建和循环选项。
         * @param[in] factories 按值接收的组件工厂，允许为空。
         * @throws std::invalid_argument 层数、粗阶数、匹配轮数、阈值或循环取值无效。
         * @note 工厂对象的复制及存储分配异常向调用方传播。
         *
         * @see emberfield::Amg::SmootherFactories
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
        /*!
         * @brief 将同一工厂的两份实例用于前平滑和后平滑。
         *
         * @param[in] options AMG 层次构建和循环选项。
         * @param[in] factory 可复制的工厂，每次调用返回独立的组件。
         * @throws std::invalid_argument AMG 选项不合法。
         * @note 粗层回退采用默认 Jacobi。工厂为空时，前后平滑也采用各自的默认值。
         */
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
         * @brief 从输入矩阵构建并提交完整的 AMG 层次。
         *
         * @details 准备期间由作用域守卫切换到矩阵设备，并在离开作用域时恢复原设备。
         * 输入先复制到设备全局存储，再转换并规范化为内部粗化格式。重复位置在规范化时求和。
         * 首层和后续各层都在原生精度下检查数值和对角，转换为应用类型后再检查逆对角。
         *
         * @par 逐层构造与停止条件
         * 当前层的运算上下文、右端项、近似解和残差随层保存。单层粗化依次检查尺寸目标、层数上限、
         * 空强图和聚合后能否严格缩小。成功粗化时保存传输表、聚合统计及已启用的平滑器，
         * 再将得到的粗矩阵用作下一层输入。停止时将当前层作为末层。
         *
         * @par 粗层路径与提交
         * 末层至多 64 行时尝试 GPU 部分主元 LU。若分解报告奇异，或末层尺寸超过直接求解容量，
         * 则调用粗层回退工厂并准备返回的平滑器。最后分配逐层访问计数，再用完整候选替换旧状态。
         * 输入矩阵在此之后可独立释放，下一次 apply 可复用本次创建的全部层资源。
         * 排序和匹配工作区仅在本次准备期间存活，供各层依次借用。
         *
         * @param[in] matrix 待准备的有限非空 CSR 方阵，借用到本函数返回。
         * @pre 调用方已同步对 matrix 的外部访问。行数小于 INT_MAX，存储条目数至多为 INT_MAX / 2。
         * 各层须满足对角要求，且所选平滑器的矩阵前置条件成立。
         * @throws std::invalid_argument 矩阵形状、结构、有限性或对角检查失败，或工厂返回空指针。
         * @throws std::length_error 矩阵转换超出原生索引容量。
         * @throws CudaError 设备切换、分配或设备运算失败。
         * @note 工厂和平滑器抛出的异常向调用方传播。候选构建失败时保留此前成功的状态。
         * @see emberfield::algorithms::multigrid::coarsenLevel
         * @see emberfield::Amg::levelStatistics
         *
         * @code{.cpp}
         * amg.setup(matrix);
         * const auto& levels = amg.levelStatistics();
         * const auto& coarsePath = amg.coarseSolver();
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
         * @brief 从零初值执行一次多重网格循环并写回首层校正。
         *
         * @details 确认已有准备状态后，核对向量长度与设备，并把 rhs 复制到首层内部向量。
         * 随后将访问计数清零，通过 CycleAdapter 把工作向量和已准备的层操作借给 Core。
         * 输出的初值不参与本次计算。
         *
         * @par 循环与写回
         * V 循环在每个可粗化层前平滑、限制残差、求粗层误差、延拓累加并后平滑。
         * W 循环在同一粗右端上再次递归，第二次继续使用第一次得到的粗层近似解。
         * F 循环先限制原右端以构造嵌套初值，再用 V 循环校正。末层根据 setup 的结果调用 LU
         * 或回退平滑。整个循环成功后才将首层解复制到 x，并保留 x 的原存储策略。
         *
         * @par 重复应用
         * 对同一矩阵的多个右端复用各层矩阵、因子、平滑器和缓冲区。
         * 每次应用的开销随实际访问的层和配置的平滑动作增长，可通过 lastCycleVisits 读取访问次数。
         * F 循环中在同一层发起的 V 校正也记作一次访问。
         *
         * @param[in] rhs 首层右端，长度等于首层行数，可与 x 引用同一对象。
         * @param[out] x 接收首层校正，长度和设备与 rhs 及首层矩阵一致。
         * @pre setup 已成功，输入输出的外部访问已同步，同一实例串行使用。
         * @throws std::logic_error 尚无已准备状态。
         * @throws std::invalid_argument 向量尺寸或设备不匹配。
         * @note 循环中抛出的异常向调用方传播，此时尚未执行最终写回，内部工作区与访问计数可能已部分更新。
         * @see emberfield::Amg::lastCycleVisits
         * @see emberfield::algorithms::multigrid::executeCycle
         *
         * @code{.cpp}
         * amg.apply(rhs, correction);
         * const auto visits = amg.lastCycleVisits();
         * // correction 保存首层校正，visits 是本次循环的统计副本。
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
         * @brief 查询当前已准备层次的层数。
         * @return 从输入层到末层的总层数。未成功准备时返回零。
         */
        std::size_t levelCount() const noexcept { return state_ ? state_->levels_.size() : 0; }
        /*!
         * @brief 取得从细到粗排列的层统计。
         * @return 当前状态中统计数组的只读引用。成功替换或销毁该状态后，引用失效。
         * @throws std::logic_error 尚无已准备状态。
         */
        const std::vector<AmgLevelStatistics>& levelStatistics() const { return state().statistics_; }
        /*!
         * @brief 取得末层停止粗化的原因。
         * @return 当前状态保存的原因字符串的只读引用。替换或销毁该状态后，引用失效。
         * @throws std::logic_error 尚无已准备状态。
         */
        const std::string& stopReason() const { return state().stopReason_; }
        /*!
         * @brief 查询当前末层选用的求解路径。
         * @return 描述直接 LU、默认 Jacobi 回退或自定义回退的只读字符串引用。替换或销毁该状态后，引用失效。
         * @throws std::logic_error 尚无已准备状态。
         */
        const std::string& coarseSolver() const { return state().coarseSolver_; }
        /*!
         * @brief 取得各层循环访问次数。
         * @return 按层号排列的只读引用。setup 后计数为零，后续有效的 apply 会重置并更新计数。
         * 循环异常中止时可见部分计数，成功替换或销毁状态后引用失效。
         * @throws std::logic_error 尚无已准备状态。
         */
        const std::vector<std::size_t>& lastCycleVisits() const { return state().visits_; }

    private:
        /**
         * @struct emberfield::Amg::Level
         * @brief 持有单层矩阵、循环向量及可选的细粗传输资源。
         *
         * @details context_ 保存矩阵快照和已绑定运算。三个工作向量等长，分别承载右端、近似解和限制前的残差。
         * 非末层拥有一份到下一层的传输表，并按阶段配置持有独立平滑器。
         * 末层的 LU 或回退平滑器由整套 State 持有。各层随 State 整体发布和释放。
         *
         * @see emberfield::Amg::CycleAdapter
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
             * @brief 从层矩阵建立迭代上下文和三个等长的设备工作向量。
             * @param[in] a 当前层的有效 CSR 方阵。
             * @pre 当前 CUDA 设备为矩阵所属设备。
             * @throws CudaError 创建设备资源或分配向量失败。
             * @note 平滑器和传输表由 setup 在确认存在下一层后准备。
             */
            explicit Level(const CsrMatrix<T, I>& a) :
                context_(a), rhs_(a.rowCount()), x_(a.rowCount()), residual_(a.rowCount()) {}
        };
        /**
         * @struct emberfield::Amg::State
         * @brief 持有一次成功准备的完整多重网格层次。
         *
         * @details levels_、statistics_ 与 visits_ 用相同层号索引。
         * 末层要么拥有可用的 LU 因子，要么拥有已准备的回退平滑器。
         * 准备期间由 setup 独占候选。发布后矩阵与传输结构固定，循环可修改工作向量和访问计数。
         * 重新准备成功或析构时，旧状态随其设备资源整体释放。
         */
        struct State {
            std::vector<std::unique_ptr<Level>> levels_; //!< 各层的独占资源，按细层至粗层顺序排列。
            std::vector<AmgLevelStatistics> statistics_; //!< 层规模与聚合统计。
            std::vector<std::size_t> visits_; //!< 最近循环访问数。
            algorithms::multigrid::CoarseFactor factor_; //!< GPU 粗层因子。
            std::unique_ptr<Smoother<T, I>> fallback_; //!< 粗层回退动作。
            std::string stopReason_, //!< 停止构造层次的原因。
                coarseSolver_; //!< 最粗层所用求解路径。
        };
        /**
         * @struct emberfield::Amg::CycleAdapter
         * @brief 将 Core 的层次调度接到 Backend 持有的矩阵和向量上。
         *
         * @details 适配器按层号提供访问计数、初值清零、前后平滑、粗解与传输。
         * 限制操作覆盖下一层的右端。延拓将下一层解累加到本层近似解。粗层回退会从当前粗层初值继续，
         * 因此 W 循环第二次访问可以保留第一次的结果。决定清零和递归时机的是 Core 的 executeCycle。
         *
         * @par 使用示例
         * 以下为外层 apply 的接入方式。state_ 在整个周期中有效，首层右端已经写入，
         * 逐层访问计数已归零。
         * @code{.cpp}
         * CycleAdapter adapter{*state_};
         * algorithms::multigrid::executeCycle(options_.cycle_, 0, adapter, true);
         * const auto& fineSolution = state_->levels_.front()->x_;
         * x.copyDataFrom(fineSolution);
         * @endcode
         */
        struct CycleAdapter {
            State& state_; //!< apply 期间的有效状态。
            /*!
             * @brief 判断给定层号是否为末层。
             * @param[in] d 从零开始的有效层号。
             * @retval true 当前层是已准备层次的末层。
             * @retval false 当前层具有可访问的下一层。
             */
            bool isCoarsest(std::size_t d) const { return d + 1 == state_.levels_.size(); }
            /*!
             * @brief 为当前层累计一次调度访问。
             * @param[in] d 从零开始的有效层号。
             */
            void begin(std::size_t d) { ++state_.visits_[d]; }
            /*!
             * @brief 将指定层的近似解清零。
             * @param[in] d 从零开始的有效层号。
             * @note 保留该层右端。
             */
            void clear(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::clear",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                l.context_.clear(l.x_);
            }
            /*!
             * @brief 用本层右端求粗层解。
             *
             * @details LU 因子可用时，以三角求解结果覆盖本层近似解。回退平滑器启用时，
             * 以当前近似解为初值执行其配置的平滑。W 循环第二次访问末层时，回退可以沿用已有初值。
             *
             * @param[in] d 末层层号。
             * @pre 调度器已准备当前右端和近似解，状态持有可用因子或回退组件。
             * @note 粗求解抛出的异常向本次 apply 传播。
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
             * @brief 用本层右端及当前解执行已配置的前平滑。
             * @param[in] d 具有下一层的有效层号。
             * @note 该阶段禁用时保留当前解。平滑器异常向调用方传播。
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
             * @brief 在延拓后的当前解上执行已配置的后平滑。
             * @param[in] d 具有下一层的有效层号。
             * @note 该阶段禁用时保留当前解。平滑器异常向调用方传播。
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
             * @brief 限制本层原右端以构建 F 循环的嵌套初值。
             * @param[in] d 具有下一层的有效层号。
             * @note 覆盖下一层右端，保留本层右端和解。
             */
            void restrictRhs(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictRhs",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                algorithms::multigrid::restrictAggregates(*l.transfer_, l.rhs_, state_.levels_[d + 1]->rhs_);
            }
            /*!
             * @brief 计算本层真实残差并生成下一层的误差右端。
             *
             * @details 先用本层矩阵、右端和当前解求 rhs - A*x，覆盖本层残差缓冲。
             * 再按本层传输表对残差求聚合和，覆盖下一层右端。这里保留本层解和下一层已有初值，
             * 由 Core 调度器决定递归时是否清零后者。
             *
             * @param[in] d 具有下一层的有效层号。
             * @pre 本层近似解已初始化，传输表和细粗向量已按相同的聚合编号准备。
             * @note 任一操作失败时，本层残差或下一层右端可能已更新。
             */
            void restrictResidual(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictResidual",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                l.context_.residual(l.rhs_, l.x_, l.residual_);
                algorithms::multigrid::restrictAggregates(*l.transfer_, l.residual_, state_.levels_[d + 1]->rhs_);
            }
            /*!
             * @brief 将下一层解延拓并累加至本层当前解。
             * @param[in] d 具有下一层的有效层号。
             * @pre 下一层解已就绪，两层向量与传输表匹配。
             * @note F 循环生成嵌套初值时由调度器先将本层解清零。
             */
            void prolong(std::size_t d) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::prolong",
                                            emberfield::NvtxColor::Magenta);
                auto& l = *state_.levels_[d];
                algorithms::multigrid::prolongAggregates(*l.transfer_, state_.levels_[d + 1]->x_, l.x_);
            }
        };
        /*!
         * @brief 创建独占的平滑器并用当前层矩阵准备它。
         * @param[in] a 将交给平滑器 setup 的层矩阵。
         * @param[in] factory 已配置的阶段工厂。
         * @pre 当前设备与 a 所属设备一致，factory 可调用。
         * @return 已完成 setup 的独占平滑器。
         * @throws std::invalid_argument 工厂返回空指针。
         * @note 工厂或组件准备的异常向上传播，已经构造的平滑器由局部对象释放。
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
         * @brief 取得当前已准备状态供只读查询。
         * @return 最近成功准备的状态引用，有效期受该状态生命周期约束。
         * @throws std::logic_error 尚无已准备状态。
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
