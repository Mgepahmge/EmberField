/**
 * @file include/Backend/Solver/Iterative/Gmres.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供固定右预条件的重启 GMRES 求解器。
 *
 * @details Gmres 通过 Solver 接口接收一个实数稀疏系统。setup 准备规范矩阵、
 * 预条件子及重启工作区。apply 将调用方给定的右端和初值交给 Core 计算，再写回近似解
 * 和真实残差报告。同一实例可为固定矩阵重复求解。
 *
 * @see emberfield::Gmres
 * @see emberfield::GmresSolverOptions
 * @see emberfield::algorithms::gmres
 */
#pragma once
#include <Backend/Solver/Iterative/Options.cuh>
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Core/Algorithms/Solver/Gmres.cuh>
#include <memory>
#include <vector>

namespace emberfield {
    /**
     * @class emberfield::Gmres
     * @brief 以重启 GMRES 求解一般实数 CSR 线性系统。
     *
     * @details Backend 持有规范 CSR 快照和重启所需资源，Core 在每个周期内构造 Krylov 基，
     * 形成校正并检查原线性系统的真实残差。可经 Solver 接口替换同类迭代求解器。
     *
     * @par 矩阵及预条件子
     * 输入为有限系数的非空 CSR 方阵，可为非对称矩阵。默认采用恒等预条件。传入的自选
     * 预条件子由求解器独占，须能针对同一矩阵准备，并在同一次求解中提供固定线性动作。
     * 使用带平滑或内层迭代的组件时，调用方应确认实际组合符合该契约。
     *
     * @par 准备顺序及资源规模
     * setup 先取得规范矩阵与执行上下文，再按有效重启维数 m 分配工作区，最后准备预条件子。
     * m 取配置重启长度、矩阵阶数和总预算的最小值。正预算时，长度为 n 的基向量有 m + 1 个，
     * 另有右端、解、真实残差、基组合和校正共五个等阶设备向量。主机端持有 Hessenberg、
     * 旋转及回代暂存，其中 Hessenberg 容量为 m(m + 1)。矩阵、预条件子和库计划另有存储开销。
     *
     * @par 应用与结果解释
     * apply 从本次提供的初值开始。重启时沿用已提交的解和真实残差，每次求解的预算独立计数。
     * 正常返回包括预算耗尽和数值中断，输出保存报告所对应的近似解。收敛只由满足阈值的
     * 真实残差确认。返回状态应与残差一同判断，尤其在 Breakdown 或 NonFinite 时。
     *
     * @par 生命周期与失败边界
     * 成功准备后外部矩阵可以释放，同一系统的多个右端可串行复用状态。矩阵改变后须重新准备。
     * setup 开始时释放原求解状态，失败后须重新成功调用 setup。apply 计算异常时，外部写回尚未开始，
     * 内部工作区可能已经更新。同一实例的准备、求解及观察者替换都须串行进行。
     *
     * @tparam T 矩阵、向量和报告精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的有符号 32 位或 64 位 CSR 索引类型，默认为 int。
     *
     * @par 使用示例
     * 下例选用对角预条件，matrix 的对角须满足该组件的准备要求。两组右端和解均与矩阵等阶、
     * 同设备，各自的解向量保存初值。求解器取得预条件子的所有权，一次准备后分别处理两组输入。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/Gmres.cuh>
     * #include <Backend/Solver/Preconditioner/Diagonal.cuh>
     * #include <memory>
     *
     * bool solveTwoSystemsWithGmres(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x,
     *     const emberfield::Vector<double>& secondRhs, emberfield::Vector<double>& secondX) {
     *     emberfield::GmresSolverOptions<double> options;
     *     options.restart_ = 20;
     *     options.maxIterations_ = 200;
     *     options.relativeTolerance_ = 1e-8;
     *
     *     auto preconditioner = std::make_unique<emberfield::DiagonalPreconditioner<double>>();
     *     std::unique_ptr<emberfield::Solver<double>> solver =
     *         std::make_unique<emberfield::Gmres<double>>(options, std::move(preconditioner));
     *     solver->setup(matrix);
     *
     *     const auto first = solver->apply(rhs, x);
     *     const auto second = solver->apply(secondRhs, secondX);
     *     return first.status_ == emberfield::SolveStatus::Converged &&
     *            second.status_ == emberfield::SolveStatus::Converged;
     * }
     * @endcode
     *
     * @see emberfield::Solver
     * @see emberfield::GmresSolverOptions
     * @see emberfield::algorithms::gmres
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Gmres final : public Solver<T, I> {
    public:
        /*!
         * @brief 校验求解选项并接管预条件子。
         *
         * @details 校验总预算与重启维数，再检查相对容差和绝对容差的数值范围。
         * 空预条件指针会在构造中替换为恒等组件。矩阵相关资源与组件的准备均推迟到 setup。
         *
         * @param[in] options 按值保存的总预算、重启维数和收敛阈值。
         * @param[in] preconditioner 转入所有权的右预条件子，空指针选用恒等动作。
         * @throws std::invalid_argument 总预算为负、重启维数小于 1、相对容差不在 [0,1) 内，
         * 或绝对容差为负或非有限值。
         * @throws std::bad_alloc 默认预条件组件分配失败。
         */
        explicit Gmres(GmresSolverOptions<T> options = {}, std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            if (options_.maxIterations_ < 0 || options_.restart_ < 1 || !std::isfinite(options_.relativeTolerance_) ||
                options_.relativeTolerance_ < 0 || options_.relativeTolerance_ >= 1 ||
                !std::isfinite(options_.absoluteTolerance_) || options_.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid GMRES options");
            }
            if (!preconditioner_) {
                preconditioner_ = std::make_unique<Identity<T, I>>();
            }
        }

        /*!
         * @brief 准备系数快照、重启工作区和右预条件状态。
         *
         * @details 清除旧求解状态，检查矩阵形状并切换到矩阵所属设备。
         * 运算上下文生成独立的规范 CSR 快照，归并重复坐标并检查规范化后的系数。
         * 以受矩阵阶数和总预算约束的重启容量构造候选工作区，再将快照传给预条件子。
         *
         * 零预算时仍准备快照及预条件子，并为初值检查保留右端、解和真实残差向量。
         * 正预算时再建立基、校正向量和小系统暂存。全部成功后替换当前状态。
         * 重新准备失败后实例未就绪，须在下一次 apply 前重新成功准备。
         * 函数退出时，作用域守卫尝试恢复调用方原来的 CUDA 设备。
         *
         * @param[in] matrix 供本次准备借用的有限非空 CSR 方阵，原对象在本函数返回后可释放。
         * @pre 外部矩阵写入已完成。调用期间矩阵保持有效，同一实例没有并发操作。
         * @throws std::invalid_argument 输入矩阵不满足求解器或预条件子的要求。
         * @throws std::length_error 矩阵超出支持范围或工作区尺寸超出可表示容量。
         * @throws std::bad_alloc 主机工作区分配失败。
         * @throws CudaError 设备切换、分配、传输或计算失败。
         * @note 预条件子及底层库抛出的其他异常向上传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Gmres::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            const auto restart = std::min(
                matrix.rowCount(), static_cast<std::size_t>(std::min(options_.restart_, options_.maxIterations_)));
            auto next = std::make_unique<State>(matrix, restart);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }

        /*!
         * @brief 从给定初值求解并把终止近似解写回目标向量。
         *
         * @details 核对向量后，在准备状态所属设备暂存右端和初值，因此允许两个实参引用同一向量。
         * Core 复用该状态的基及暂存。周期内的递推估计与周期边界的真实残差使用不同的事件标记。
         * 回调在 apply 内同步发生，最终事件先于外部输出复制。
         *
         * 正常返回时将当前近似解写入 x 的原有分配。Core 计算或预条件应用抛出异常时尚未开始写回。
         * 写回本身若发生复制错误，输出可能已部分更新。函数退出时尝试恢复调用方原设备。
         *
         * @param[in] rhs 与系数矩阵等阶的右端项，可和 x 引用同一向量。
         * @param[in,out] x 进入时保存初值，正常返回时保存终止近似解。
         * @pre 已成功 setup，向量与矩阵同设备，外部冲突访问已结束。观察者须满足借用与禁止重入约定。
         * @return 终止状态、尝试次数和写回解对应的真实残差。右端范数为零时相对残差字段沿用绝对残差。
         * @throws std::logic_error 求解器尚未准备。
         * @throws std::invalid_argument 向量的长度或设备不匹配。
         * @note 预条件子、设备复制和底层计算抛出的异常向上传播。
         */
        SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Gmres::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("GMRES requires setup");
            }
            auto& state = *state_;
            const auto device = state.x_.deviceId();
            iteration::validateVectors(state.x_.size(), device, rhs, x);
            linalg::detail::OperationScope scope(device);
            state.rhs_.copyDataFrom(rhs);
            state.x_.copyDataFrom(x);
            auto operations = state.context_.operations();
            auto observe = [this](const IterationInfo<T>& info) noexcept { this->notifyIteration(info); };
            const auto report =
                algorithms::gmres(options_.maxIterations_, options_.relativeTolerance_, options_.absoluteTolerance_,
                                  operations, *preconditioner_, state.workspace(), observe);
            x.copyDataFrom(state.x_);
            return report;
        }

    private:
        /**
         * @struct emberfield::Gmres::State
         * @brief 独占系数矩阵和可跨重启与右端复用的求解工作区。
         *
         * @details context_ 持有规范矩阵及执行计划，设备上的右端、解与其他工作向量均按系统
         * 阶数分配。basis_ 持有每个独立基向量，主机暂存则按有效重启维数分配。
         * 构造失败时已取得的资源由成员析构释放。setup 通过转移候选指针发布该状态。
         * apply 通过 workspace() 借出缓冲区，见 Gmres 的使用示例。
         */
        struct State {
            /*!
             * @brief 在当前设备创建全长向量，按重启维数创建主机暂存。
             *
             * @details 正容量时分配 restart + 1 个基向量，并以相同列距分配 Hessenberg。
             * 零容量时基、组合及校正向量保持为空。分配失败会销毁已完成构造的成员。
             *
             * @param[in] matrix 所求系统的系数矩阵，用于生成规范快照及确定向量长度。
             * @param[in] restart 已受阶数与总预算约束的重启维数，零表示仅检查初值。
             * @pre 当前设备与 matrix 所属设备一致。
             * @throws std::length_error 主机工作区尺寸超出支持范围。
             * @throws std::bad_alloc 主机暂存或容器分配失败。
             * @throws CudaError 设备资源分配或初始化失败。
             */
            State(const CsrMatrix<T, I>& matrix, std::size_t restart) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), residual_(matrix.rowCount()),
                combination_(restart ? matrix.rowCount() : 0), correction_(combination_.size()),
                hessenberg_(detail::checkedProduct(restart, restart + 1)), cosine_(restart), sine_(restart),
                leastSquares_(restart + 1), coefficients_(restart) {
                if (restart != 0) {
                    basis_.reserve(restart + 1);
                    for (std::size_t j = 0; j <= restart; ++j) {
                        basis_.emplace_back(matrix.rowCount());
                    }
                }
            }

            /*!
             * @brief 借出 Core 迭代使用的向量及主机暂存。
             *
             * @details 向量按引用借用，基与主机暂存通过 span 借用。
             * 多个视图共享可写状态，借用者须串行执行并保证状态存活。
             *
             * @return 只读右端及可写工作资源的借用视图。
             */
            algorithms::GmresWorkspace<T> workspace() noexcept {
                return {rhs_,        x_,      residual_, combination_,  correction_,  basis_,
                        hessenberg_, cosine_, sine_,     leastSquares_, coefficients_};
            }

            linalg::IterationContext<T, I> context_; //!< 拥有规范矩阵和可复用运算计划。
            Vector<T> rhs_, //!< 暂存的输入右端。
                x_, //!< 暂存的初值及近似解。
                residual_, //!< 真实残差。
                combination_, //!< 原基的线性组合。
                correction_; //!< 右预条件动作的输出。
            std::vector<Vector<T>> basis_; //!< 设备上的 Arnoldi 基向量。
            std::vector<T> hessenberg_, //!< 主机端的列主序小矩阵。
                cosine_, //!< 逐列旋转的余弦。
                sine_, //!< 逐列旋转的正弦。
                leastSquares_, //!< 已旋转的小型右端。
                coefficients_; //!< 投影及回代的复用暂存。
        };

        GmresSolverOptions<T> options_; //!< 固定求解配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 在 setup 中准备的右预条件组件。
        std::unique_ptr<State> state_; //!< 当前已准备矩阵及工作区。
    };
} // namespace emberfield
