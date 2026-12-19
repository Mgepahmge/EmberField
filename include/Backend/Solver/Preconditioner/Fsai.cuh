/**
 * @file include/Backend/Solver/Preconditioner/Fsai.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供固定一跳模式的 GPU FSAI 预条件接口。
 *
 * @details Fsai 从系数矩阵准备稀疏逆因子，拥有设备上的因子、显式转置及重复应用所需的
 * SpMV 资源。模式计数与逐行分解由 Core 完成，Backend 负责候选资源的计量、准备与提交。
 *
 * FsaiPreOptions 控制因子行宽和主体准备预算。独立的前、后平滑工厂可为同一系数矩阵
 * 准备两个阶段。该组件可独立应用，也可交给外层求解器，由求解器负责调用 setup。
 *
 * @see emberfield::Fsai
 * @see emberfield::FsaiPreOptions
 * @see emberfield::algorithms::fsai::buildFactors
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Options.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
#include <Core/Algorithms/Solver/Fsai.cuh>
#include <Core/Operators/Sparse/SpmvResources.cuh>

namespace emberfield {
    /**
     * @class emberfield::Fsai
     * @brief 构建并复用稀疏逆因子，为对称正定系统提供预条件校正。
     *
     * @details 主体在固定的一跳模式上构造下三角因子 G，以 GᵀG 近似 A⁻¹。
     * 每行保留对角和至多若干最强的直接下三角邻居。当行宽取 1 时，主体退化为正对角逆缩放。
     * 幅度及对角缩放决定候选邻居的排序，截断后所得因子随矩阵系数而定。
     *
     * @par 输入矩阵与数值契约
     * 原矩阵为非空对称正定 CSR 方阵。规范化后的系数须有限，正对角及其倒数须可在 T 中表示，
     * 对称位置的系数须精确相等，缺失条目按零比较。准备会检查这些条件并检测局部因子失效，
     * 全矩阵的正定性由调用方保证。输入支持 32 位和 64 位索引，行数加一和因子条目数上界
     * 均须满足内部 32 位扫描与转置接口的容量限制。
     *
     * @par 准备、应用与平滑
     * 1. setup 在矩阵设备上构造 G 和 Gᵀ，并为两次独立的 SpMV 分配句柄、描述符及暂存。
     *    两次乘法之间的向量和外部存储适配向量同样在此时分配。
     * 2. 前后平滑分别由各自工厂启用。空工厂或零调用次数省略相应阶段，
     *    此时该阶段等价于恒等平滑。启用工厂每次返回一个尚未准备的独占平滑器。
     *    setup 用绑定同一系数矩阵的规范快照准备各阶段。
     * 3. apply 执行覆盖式校正。省略前平滑时直接计算 Gᵀ(G rhs)。启用前平滑时从零得到
     *    初步校正，再对剩余残差应用主体并累加增量。后平滑使用原右端从已有校正继续更新。
     *    前后阶段的调用次数与平滑器自身的扫掠次数分别配置。
     *
     * @par 所有权、复用与失败边界
     * 实例独占因子、乘法计划、缓冲区和已准备的平滑器。准备成功后可释放外部系数矩阵，
     * 也可为同一矩阵反复应用不同的右端。矩阵数值或结构改变后须重新 setup。
     * 重新准备期间候选及旧状态可同时占用设备内存。候选完全成功后才替换旧状态，
     * 失败时可继续用上一次成功准备所对应的矩阵进行校正。
     *
     * 同一实例的 setup 与 apply 须串行调用。两次乘法和所需复制完成后才返回。
     * 通过 Preconditioner 接入 PCG 时，应保证整套预条件动作固定、线性且对称正定。
     * 启用任意平滑器时，这一契约由调用方按实际组合判断。
     *
     * @tparam T 矩阵、因子和向量的实数精度，支持 float 和 double。
     * @tparam I 输入 CSR 的有符号 32 位或 64 位索引类型，默认 int。
     *
     * @par 使用示例
     * 以下示例把 FSAI 交给 PCG。matrix、rhs 和 x 已经分配在同一设备上，
     * 向量长度等于矩阵阶数，x 保存本次求解的初值。PCG 取得预条件子的所有权并负责准备。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/Pcg.cuh>
     * #include <Backend/Solver/Preconditioner/Fsai.cuh>
     *
     * bool solveWithFsai(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::FsaiPreOptions<double> preOptions;
     *     preOptions.maxRowEntries_ = 8;
     *     auto preconditioner = std::make_unique<emberfield::Fsai<double>>(preOptions);
     *
     *     emberfield::PcgSolverOptions<double> solverOptions;
     *     solverOptions.relativeTolerance_ = 1e-8;
     *     emberfield::Pcg<double> solver(solverOptions, std::move(preconditioner));
     *     solver.setup(matrix);
     *     const auto report = solver.apply(rhs, x);
     *     return report.status_ == emberfield::SolveStatus::Converged;
     * }
     * @endcode
     *
     * 也可独立调用预条件子，如下分别配置前后平滑。两个工厂按值捕获配置，
     * 并返回互相独立的 Jacobi 实例。两个右端及两个已分配的校正向量均与矩阵同设备、等阶。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Fsai.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     *
     * void applySmoothedFsai(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& correction,
     *     const emberfield::Vector<double>& nextRhs, emberfield::Vector<double>& nextCorrection) {
     *     const emberfield::JacobiSmrOptions<double> preOptions{1, 0.75};
     *     const emberfield::JacobiSmrOptions<double> postOptions{2, 0.75};
     *     emberfield::Fsai<double>::SmootherFactories factories;
     *     factories.pre_ = [preOptions] {
     *         return std::make_unique<emberfield::Jacobi<double>>(preOptions);
     *     };
     *     factories.post_ = [postOptions] {
     *         return std::make_unique<emberfield::Jacobi<double>>(postOptions);
     *     };
     *     factories.preApplications_ = 2;
     *     factories.postApplications_ = 1;
     *
     *     emberfield::Fsai<double> action({}, std::move(factories));
     *     action.setup(matrix);
     *     action.apply(rhs, correction);
     *     action.apply(nextRhs, nextCorrection);
     * }
     * @endcode
     *
     * @see emberfield::Preconditioner
     * @see emberfield::FsaiPreOptions
     * @see emberfield::PreconditionerSmootherFactories
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Fsai final : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 独立的前后平滑配置。

        /*!
         * @brief 校验并保存 FSAI 主体选项及可选的平滑工厂。
         *
         * @details 默认采用含对角最多 16 项的一跳模式并省略前后平滑。
         * 构造只保存行宽、预算和阶段配置。系数快照、平滑器实例和 CUDA 资源
         * 到 setup 时才创建。
         *
         * @param[in] options 主体行宽及显式设备分配预算，按值保存。
         * @param[in] factories 独立的前后工厂和调用次数，按值接收并移入实例。允许任一工厂为空。
         * @throws std::invalid_argument 行宽不在 1 至 16 内，或预算为零。
         * @note 工厂按引用捕获的对象须在随后调用这些工厂的各次 setup 中保持有效。
         */
        explicit Fsai(FsaiPreOptions<T> options = {}, SmootherFactories factories = {}) :
            options_(options), factories_(std::move(factories)) {
            if (options_.maxRowEntries_ < 1 || options_.maxRowEntries_ > operators::fsai::maxRowEntries ||
                options_.maxDeviceBytes_ == 0) {
                throw std::invalid_argument("Invalid FSAI options");
            }
        }

        /*!
         * @brief 从系数矩阵准备并提交一套完整的候选校正资源。
         *
         * @details 校验矩阵形状并临时进入矩阵设备，按输入 CSR 容量为快照计量，
         * 同时预留四个 SpMV 占位向量和三个主体工作向量的字节。随后取得独立的规范设备快照。
         * 规范化合并重复坐标，再校验快照系数有限。
         *
         * @par 分配顺序
         * Core 构造设备因子和转置，计量因子数组及显式构造暂存。随后用这两份矩阵建立
         * 独立的 SpMV 计划，计量两份库查询得到的显式暂存，并分配主体工作向量。
         * 启用了任一平滑阶段时，再准备阶段上下文、组件及工作向量。
         * 阶段资源、规范化内部临时区和库隐藏分配独立于主体预算。
         *
         * @par 提交与恢复
         * 主体与启用的平滑阶段全部准备好后才一并替换当前状态。此前发生异常会释放候选资源。
         * 若已有成功状态，可继续用于原先准备的系统。首次准备失败时实例仍等待 setup。
         * 函数退出时尝试恢复调用前的 CUDA 设备。
         *
         * @param[in] matrix 非空对称正定 CSR 方阵，决定准备与后续应用的 CUDA 设备。
         * @pre 矩阵的外部写入已结束，调用期间输入保持有效，同一实例没有其他操作。
         * @pre 全局正定性由调用方保证。
         * @throws std::invalid_argument 形状、系数、对角、对称性或局部因子无效，或启用工厂返回空指针。
         * @throws std::length_error 索引容量或显式设备分配预算不足。
         * @throws CudaError 设备切换、分配、复制或设备计算失败。
         * @throws std::runtime_error cuSPARSE 资源、转置或 SpMV 暂存查询失败。
         * @note 工厂和平滑器准备抛出的异常原样传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE("emberfield::Fsai::setup");
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto remaining = options_.maxDeviceBytes_;
            const auto n = matrix.rowCount();
            algorithms::fsai::reserve(remaining, n + 1, sizeof(I));
            algorithms::fsai::reserve(remaining, matrix.nonZeroCount(), sizeof(I) + sizeof(T));
            algorithms::fsai::reserve(remaining, n, 7 * sizeof(T));
            auto snapshot = linalg::detail::freezeCanonical(matrix);
            auto factors = algorithms::fsai::buildFactors(snapshot.matrix(), options_.maxRowEntries_, remaining);
            auto candidate = std::make_unique<State>(std::move(factors), remaining);
            auto stages = iteration::PreconditionerSmoothing<T, I>::prepare(matrix, factories_);
            state_ = std::move(candidate);
            stages_ = std::move(stages);
        }

        /*!
         * @brief 从给定右端计算预条件校正并覆盖输出向量。
         *
         * @details 复用最近一次成功准备的设备资源。省略前后阶段时，Global 向量直接
         * 参与设备乘法，其他存储类型通过预留向量复制适配。主体先写入独立中间向量，
         * 随后再将转置乘积写入输出，因此允许原右端与输出引用同一向量。
         *
         * 启用前后阶段时，先暂存原右端，再按预条件校正顺序组合平滑和主体动作。
         * 所有阶段成功后才开始将内部校正写回外部输出。每次独立生成校正，初始 x 的内容无需设定。
         *
         * @param[in] rhs 输入右端或外层迭代的残差，长度等于已准备矩阵的阶数，可与 x 别名。
         * @param[out] x 已按矩阵阶数分配的校正向量，成功时完整覆盖。
         * @pre 实例已成功 setup。向量及状态的 CUDA 设备相容，冲突的异步访问已结束，同一实例串行使用。
         * @throws std::logic_error 实例尚无成功准备的状态。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws CudaError 设备切换、复制或平滑阶段的设备操作失败。
         * @throws std::runtime_error SpMV 提交或同步失败。
         * @note 平滑器异常原样传播。失败时内部工作区可能已更新，直接写入或写回失败时 x 可能部分更新。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE("emberfield::Fsai::apply");
            if (!state_) {
                throw std::logic_error("FSAI requires setup");
            }
            if (stages_) {
                stages_->apply(rhs, x, [this](const Vector<T>& input, Vector<T>& output) { correct(input, output); });
            }
            else {
                correct(rhs, x);
            }
        }

    private:
        /*!
         * @brief 执行已准备的 FSAI 主体校正，并适配外部向量的存储策略。
         *
         * @details 先核对长度和设备，再进入因子所属设备。输入为 Global 时借用其原始存储，
         * 其他存储经 input_ 取得设备副本。Global 输出直接作为第二次 SpMV 的目标，
         * 其他输出先由 result_ 接收校正，再复制给调用方。两次乘法通过独立的 intermediate_
         * 衔接，因此即使 rhs 和 x 共用同一设备向量也能正确读取原右端。
         *
         * @param[in] rhs 原右端，或前平滑后的剩余残差。
         * @param[out] x 主体校正，尺寸和设备须与已准备因子相容。
         * @pre state_ 已就绪，输入与输出的外部访问已协调。
         * @throws std::invalid_argument 向量长度、设备或复制契约不匹配。
         * @throws CudaError 设备切换或向量复制失败。
         * @throws std::runtime_error SpMV 提交或同步失败。
         */
        void correct(const Vector<T>& rhs, Vector<T>& x) {
            auto& s = *state_;
            iteration::validateVectors(s.factor_.rowCount(), s.factor_.rowOffsets().deviceId(), rhs, x);
            linalg::detail::OperationScope scope(s.factor_.rowOffsets().deviceId());
            const auto* input = &rhs;
            if (rhs.memoryType() != MemoryType::Global) {
                s.input_.copyDataFrom(rhs);
                input = &s.input_;
            }
            auto& output = x.memoryType() == MemoryType::Global ? x : s.result_;
            algorithms::fsai::apply(s.forward_.view(), s.backward_.view(), *input, s.intermediate_, output);
            if (&output != &x) {
                x.copyDataFrom(output);
            }
        }

        /**
         * @struct emberfield::Fsai::State
         * @brief 独占一次成功准备得到的因子、乘法计划和主体工作向量。
         *
         * @details 两份乘法计划分别借用本对象持有的 G 和 Gᵀ。因子成员先声明，
         * 确保构造时因子已位于最终存储位置，析构时描述符先于因子数组销毁。
         * 三个向量均与因子同设备且等阶，依次承担输入适配、中间乘积和输出适配。
         * setup 在堆上构造候选状态，成功时转移指针所有权，因子及关联描述符保持原地址。
         */
        struct State {
            CsrMatrix<T, int> factor_, //!< 下三角因子 G 的设备 CSR。
                transpose_; //!< Gᵀ 的独立设备 CSR。
            operators::SpmvResources<T, int> forward_, //!< 绑定 factor_ 的乘法资源。
                backward_; //!< 绑定 transpose_ 的乘法资源。
            Vector<T> input_, //!< 非 Global 右端的设备副本。
                intermediate_, //!< 第一次乘法所得的中间向量。
                result_; //!< 输出为非 Global 时接收第二次乘法的结果。

            /*!
             * @brief 接管已构造的因子并绑定其乘法计划。
             *
             * @details 先移动两份矩阵，再建立各自的描述符和暂存，最后分配三个工作向量。
             * 若任一步失败，已完成构造的成员自动释放，候选对象无法交给 apply 使用。
             *
             * @param[in] factors 按值接收的同设备矩阵对。first 为 G，second 为 Gᵀ。
             * @param[in,out] remaining 主体候选的剩余字节计数，用于扣除两份 SpMV 显式暂存。
             * @pre 当前设备为因子设备，计划的占位向量和本对象的三个工作向量已预先计量。
             * @throws std::length_error 乘法暂存超过剩余预算。
             * @throws CudaError 设备内存分配或设备查询失败。
             * @throws std::runtime_error 乘法描述符、句柄或暂存查询失败。
             * @note 若后续构造失败，前面成功分配的暂存可能已经扣减余额。
             */
            State(std::pair<CsrMatrix<T, int>, CsrMatrix<T, int>> factors, std::size_t& remaining) :
                factor_(std::move(factors.first)), transpose_(std::move(factors.second)), forward_(factor_, &remaining),
                backward_(transpose_, &remaining), input_(factor_.rowCount()), intermediate_(factor_.rowCount()),
                result_(factor_.rowCount()) {}
        };

        FsaiPreOptions<T> options_; //!< 因子行宽与主体候选准备预算。
        SmootherFactories factories_; //!< 两个阶段各自的工厂及每次应用的调用次数。
        std::unique_ptr<State> state_; //!< 最近成功的主体资源，首次准备成功前为空。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 与主体配套提交的可选平滑资源。
    };
} // namespace emberfield
