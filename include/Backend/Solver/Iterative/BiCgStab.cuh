/**
 * @file include/Backend/Solver/Iterative/BiCgStab.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供面向一般稀疏系统的预条件 BiCGStab 求解器。
 *
 * @details Backend 构造矩阵快照、SpMV 和 BLAS 执行资源并管理右预条件组件。Core
 * 算法用两段搜索方向更新当前解，执行残差刷新并给出终止报告。
 *
 * 系数不变时可复用准备状态处理新右端项，apply 总是从调用方提供的初值开始。
 */
#pragma once
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Amg.cuh>
#include <Core/Algorithms/Solver/BiCgStab.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <cmath>

namespace emberfield {
    /**
     * @brief 配置求解容差、迭代上限及真实残差刷新周期。
     * @code{.cpp}
     * BiCgStabOptions<double> options;
     * options.relativeTolerance_ = 1e-10;
     * @endcode
     */


    /**
     * @class emberfield::BiCgStab
     * @brief 实现右预条件 BiCGStab，默认组合 AMG，可注入任意 Preconditioner。
     * @details 不直接调用 CUDA 内核或库句柄。所有向量、矩阵运算通过独立接口执行。
     * 返回前总是重算真实残差；递推残差达到阈值但真实残差未达标时重启递推。
     * 实例不可并发调用。setup 失败使本求解器失效，必须重新成功 setup。
     * @par 依赖与所有权
     * BiCgStab 是 Solver，独占一个可替换的 Preconditioner 和一组 State 工作向量。
     * 不继承预条件子、不直接访问其内部层次，也不直接发射 CUDA 内核。
     * 预条件子必须在同一次 apply 内表示固定的线性动作，否则本算法的递推假设不成立。
     * @par 数学约定
     * 使用右预条件：先计算 phat=M^-1*p，再用 v=A*phat；第二方向同样计算 shat 和 t。
     * x 始终是原方程的物理解，输入初值不作预条件变换。
     * 停止阈值为 max(atol,rtol*||rhs||2)，返回报告使用真实残差 rhs-A*x。
     * @par 可靠性与终止
     * 递推残差只用于触发候选收敛检查；实际收敛必须通过重新计算的真实残差确认。
     * 周期刷新或候选收敛校验失败后，以真实残差重置影子残差并重新开始方向递推。
     * 零分母、零 rho 或零 omega 报告 Breakdown；非有限标量报告 NonFinite。
     * 这些检测不能替代矩阵条件数分析，也不保证任意非奇异矩阵都能收敛。
     * @par 生命周期与异常
     * setup 保存矩阵快照并分配固定数量的长度为 n 的向量；外部矩阵随后可销毁。
     * 新 setup 开始即清空旧 State，以免注入预条件子 setup 失败后出现状态不一致。
     * apply 同步返回并保留输出存储；正常数值失败返回当前近似解和报告，调用或 CUDA
     * 错误通过异常传播。抛异常时不会将内部迭代结果复制回外部 x。
     * @par 使用示例
     * @code{.cpp}
     * // matrix 是非空方阵，rhs 和 x 已在同一设备分配，x 保存初值。
     * BiCgStabOptions<double> options;
     * options.relativeTolerance_ = 1e-9;
     * // 使用恒等预条件时另需包含 Backend/Solver/Preconditioner/Identity.cuh。
     * auto preconditioner = std::make_unique<Identity<double>>();
     * BiCgStab<double> solver(options, std::move(preconditioner));
     *
     * solver.setup(matrix);
     * const auto result = solver.apply(rhs, x);
     * if (result.status_ == SolveStatus::Converged) {
     *     // 使用 x 继续后处理。
     * }
     * else {
     *     // 根据终止状态与真实残差决定是否保留当前近似解。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BiCgStab final : public Solver<T, I> {
    public:
        /*!
         * @brief 保存配置并接管预条件子。
         *
         * @details 校验最大迭代数、残差刷新周期和容限，并接管右预条件对象。空指针选择默认 AMG，用于在 setup
         * 阶段依据矩阵构建层次。
         *
         * 可以注入其他满足固定线性动作契约的预条件对象，其具体数学要求由实现定义。构造完成后须先调用
         * setup，再进入求解。
         *
         * @throws std::invalid_argument 迭代配置或容限非法。
         *
         * @param[in] options 求解配置。
         * @param[in] preconditioner 可选预条件子。
         * @pre 迭代数非负，刷新周期正，容差有限，0<=rtol<1，atol>=0。
         * @note 无返回值。
         * @code{.cpp}
         * BiCgStab<double> solver(options, std::make_unique<Identity<double>>());
         * @endcode
         */
        explicit BiCgStab(BiCgStabOptions<T> options = {}, std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            if (options.maxIterations_ < 0 || options.residualRefreshInterval_ < 1 ||
                !std::isfinite(options.relativeTolerance_) || options.relativeTolerance_ < 0 ||
                options.relativeTolerance_ >= 1 || !std::isfinite(options.absoluteTolerance_) ||
                options.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid BiCGStab options");
            }
            if (!preconditioner_) {
                preconditioner_ = std::make_unique<Amg<T, I>>();
            }
        }
        /*!
         * @brief 建立矩阵快照、工作向量和预条件子。
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵，并满足所选预条件子的条件。
         * @note 无返回值。
         * @code{.cpp}
         * solver.setup(a);
         * @endcode
         * @details 顺序为：撤销就绪状态、检查方阵、建立执行上下文和缓存、初始化预条件子、
         * 发布新状态。通过后两次 apply 可复用同一矩阵状态而求解不同右端项。
         * @throws std::invalid_argument 输入或预条件条件不满足。
         * @note 任一步失败都要求重新成功 setup；不承诺保留上一次可用状态。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BiCgStab::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }
        /*!
         * @brief 从给定初值求解，保留输出策略，允许 rhs 与 x 别名。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出近似解。
         * @pre setup 成功，尺寸设备匹配。
         * @return 收敛、达到上限、递推崩溃或非有限数状态及真实残差。
         * @code{.cpp}
         * auto result = solver.apply(b, x);
         * @endcode
         * @details rhs 和 x 先被分别暂存，支持两者别名。初值满足真实残差阈值时返回零次迭代。
         * MaxIterations、Breakdown、NonFinite 都是正常报告，不应仅凭函数返回就认定求解成功。
         * 零右端项时 relativeResidual_ 定义为绝对残差；通常应提供可达到的绝对容差。
         * @throws std::logic_error 尚未成功 setup 或最近一次 setup 失败。
         * @throws std::invalid_argument 向量尺寸或设备不匹配。
         */
        SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BiCgStab::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("BiCGStab requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            const auto report = solve();
            x.copyDataFrom(s.x_);
            return report;
        }

    private:
        /**
         * @struct emberfield::BiCgStab::State
         * @brief 保存矩阵上下文与固定工作向量。
         * @code{.cpp}
         * State state(matrix);
         * @endcode
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 系数矩阵及持久化执行上下文。
            Vector<T> rhs_, //!< 右端项的内部副本。
                x_; //!< 当前近似解。
            Vector<T> r_, //!< 当前残差。
                shadow_, //!< 影子残差。
                p_, //!< 当前搜索方向。
                v_, //!< 预条件方向的矩阵乘积。
                s_, //!< 第一段更新后得到的中间残差。
                t_; //!< 预条件中间残差的矩阵乘积。
            Vector<T> preconditionedP_, //!< 经预条件的搜索方向。
                preconditionedS_; //!< 经预条件的中间残差。
            /*!
             * @brief 分配全部缓存。
             * @param[in] matrix 系数矩阵。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * State state(matrix);
             * @endcode
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
                shadow_(matrix.rowCount()), p_(matrix.rowCount()), v_(matrix.rowCount()), s_(matrix.rowCount()),
                t_(matrix.rowCount()), preconditionedP_(matrix.rowCount()), preconditionedS_(matrix.rowCount()) {}
        };
        /*!
         * @brief 组合已准备资源并调用不拥有状态的算法，无参数。
         * @pre setup成功。
         * @return 数值报告；异常不提交外部输出。
         * @code{.cpp}
         * auto report = solve();
         * @endcode
         */
        SolveResult<T> solve() {
            auto& s = *state_;
            auto observe = [this](const IterationInfo<T>& info) noexcept { this->notifyIteration(info); };
            auto operations = s.context_.operations();
            return algorithms::biCgStab(options_, operations, *preconditioner_,
                                        algorithms::BiCgStabWorkspace<T>{s.rhs_, s.x_, s.r_, s.shadow_, s.p_, s.v_,
                                                                         s.s_, s.t_, s.preconditionedP_,
                                                                         s.preconditionedS_},
                                        observe);
        }
        BiCgStabOptions<T> options_; //!< 固定求解配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 独立的可替换预条件组件。
        std::unique_ptr<State> state_; //!< 当前 setup 对应的状态。
    };
} // namespace emberfield
