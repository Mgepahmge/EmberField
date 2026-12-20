/**
 * @file include/Backend/Solver/Iterative/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供预条件 Chebyshev 半迭代求解。
 *
 * @details Backend 持有固定预条件子、矩阵运算计划和设备工作向量，Core 判断真实残差与终止。
 */
#pragma once
#include <Backend/Solver/Iterative/Options.cuh>
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Core/Algorithms/Solver/Chebyshev.cuh>

namespace emberfield {
    /**
     * @class emberfield::Chebyshev
     * @brief 从调用方的初值执行按真实残差停止的预条件 Chebyshev 半迭代。
     *
     * @details 求解器接管一个固定预条件子，传入空指针时构造恒等预条件子。
     * 每轮先对真实残差施加预条件动作，再通过多项式递推组合本轮预条件残差和上一方向。
     * 更新近似解后重算原系统的真实残差，供终止判断和迭代观察使用。
     *
     * @par 矩阵与谱契约
     * 输入须为非空有限 CSR 方阵。设预条件子的实际校正映射为 B，谱区间须覆盖 BA 的完整正谱。
     * 使用恒等预条件时给出 A 的谱区间。通常要求 A 和 B 均为对称正定，且 B 在求解过程中为固定线性动作。
     * 调用方提供谱区间并保证这些条件。矩阵改变后须重新准备，若原区间已不适用则用新的配置构造求解器。
     * setup() 准备实际预条件子，求解器从配置读取 BA 的区间。若 B 使用自动选段的 ChebyshevPreconditioner，
     * 该组件准备时获得的区间对应其主体的 D⁻¹A，外层求解器仍须配置完整预条件动作对应的区间。
     *
     * @par 准备、应用与复用
     * setup() 在矩阵设备上准备独立的规范 CSR 快照、矩阵运算计划、预条件子及五个等阶工作向量。
     * 成功后可释放原矩阵。多个右端可复用同一准备状态，每次 apply() 暂存右端和初值并启动新的递推。
     * 右端和 x 可以是同一向量，向量长度、设备须与准备矩阵一致。
     *
     * @par 终止与失败边界
     * 停止阈值为绝对容差与相对容差乘右端二范数的较大值。零预算只评估初值。
     * 初始、每轮及最终事件使用真实残差，最终事件在写回前发出。
     * 重新准备前释放旧求解状态，准备失败后须重新成功 setup()。算法正常返回时写回终态近似解，
     * 调用方按状态区分收敛、预算耗尽和非有限数值。运算及预条件异常向外传播，内部工作区可能已经更新。
     * 同一实例上的操作须串行。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型，默认 int。
     * @see emberfield::ChebyshevSolverOptions
     * @see emberfield::algorithms::chebyshev
     *
     * @par 使用示例
     * 调用方提供对角预条件后算子的谱区间，以及同设备右端和已初始化的 x。求解器接管对角预条件子。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/Chebyshev.cuh>
     * #include <Backend/Solver/Preconditioner/Diagonal.cuh>
     * #include <memory>
     * #include <utility>
     *
     * emberfield::SolveResult<double> solveWithChebyshev(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, double lower, double upper) {
     *     emberfield::ChebyshevSolverOptions<double> options;
     *     options.lowerEigenvalue_ = lower;
     *     options.upperEigenvalue_ = upper;
     *     options.maxIterations_ = 200;
     *     options.relativeTolerance_ = 1e-8;
     *     auto diagonal = std::make_unique<emberfield::DiagonalPreconditioner<double>>();
     *     emberfield::Chebyshev<double> solver(options, std::move(diagonal));
     *     solver.setup(matrix);
     *
     *     const auto result = solver.apply(rhs, x);
     *     // 调用方检查 result.status_ 后使用 x，并可读取 result.residualNorm_。
     *     return result;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Chebyshev final : public Solver<T, I> {
    public:
        /*!
         * @brief 保存外层选项并接管预条件子。
         *
         * @details 构造检查非负迭代预算、有限且处于 [0, 1) 的相对容差及有限非负的绝对容差。
         * 谱区间须有效。传入空指针时创建 Identity。矩阵相关准备在 setup 中执行。
         *
         * @param[in] options 求解预算、停止阈值及算法专用参数。
         * @param[in] preconditioner 待接管的预条件子，允许为空。
         * @throws std::invalid_argument 求解参数超出有效范围。
         * @note 默认预条件子的构造异常向调用方传播。
         */
        explicit Chebyshev(ChebyshevSolverOptions<T> options,
                           std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            algorithms::validateChebyshevInterval(options.lowerEigenvalue_, options.upperEigenvalue_);
            if (options.maxIterations_ < 0 || !std::isfinite(options.relativeTolerance_) ||
                options.relativeTolerance_ < 0 || options.relativeTolerance_ >= 1 ||
                !std::isfinite(options.absoluteTolerance_) || options.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid Chebyshev options");
            }
            if (!preconditioner_) {
                preconditioner_ = std::make_unique<Identity<T, I>>();
            }
        }

        /*!
         * @brief 准备规范矩阵、运行上下文和预条件状态。
         *
         * @details 释放原求解状态后校验形状，切换到矩阵设备并构造候选上下文和向量。
         * 将上下文持有的规范矩阵传给预条件子的 setup，全部准备成功后发布候选。
         * 准备失败后求解器处于未就绪状态。
         *
         * @param[in] matrix 输入 CSR 方阵，借用至本函数返回。
         * @pre 矩阵外部写入已经完成，同一实例无并发操作。
         * @throws std::invalid_argument 矩阵形状、规范化后的数值或预条件组件的输入条件不满足。
         * @throws std::length_error 矩阵尺寸或条目数超出相关运算支持范围。
         * @throws CudaError 设备切换、分配或 CUDA 操作失败。
         * @note 数学库及预条件子报告的其他异常向上传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Chebyshev::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }

        /*!
         * @brief 从调用方的初值执行预条件 Chebyshev 求解。
         *
         * @details 验证向量后先保存右端和初值，允许 rhs 与 x 引用同一对象。
         * 将工作区、预条件子与同步观察接口交给 Core。此路径按真实残差返回 Converged、MaxIterations 或 NonFinite。
         * 最终观察事件在输出复制前发出。算法抛出异常时尚未开始写回，内部缓存可能已更新。
         * 算法正常返回后将近似解复制到目标原有分配。
         *
         * @param[in] rhs 输入右端项。
         * @param[in,out] x 调用前已初始化的近似解，返回后保存终止近似解。
         * @pre 已成功 setup。两个向量与准备矩阵同阶同设备，外部冲突访问已完成。
         * @return Core 返回的状态、轮数和最终真实残差。零右端时相对残差字段沿用绝对残差。
         * @throws std::logic_error 求解器尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @note 运算和预条件子异常向上传播。
         */
        SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Chebyshev::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Chebyshev requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto ops = s.context_.operations();
            auto notify = [this](const IterationInfo<T>& info) noexcept { this->notifyIteration(info); };
            const auto result =
                algorithms::chebyshev(options_.maxIterations_, options_.relativeTolerance_, options_.absoluteTolerance_,
                                      options_.lowerEigenvalue_, options_.upperEigenvalue_, ops, *preconditioner_,
                                      s.rhs_, s.x_, s.residual_, s.correction_, s.direction_, notify);
            x.copyDataFrom(s.x_);
            return result;
        }

    private:
        /**
         * @struct emberfield::Chebyshev::State
         * @brief 持有当前规范矩阵的迭代上下文及右端、近似解、残差、预条件校正及递推方向。
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 系数快照及设备运算资源。
            Vector<T> rhs_, //!< 本次求解的右端副本。
                x_, //!< 当前近似解。
                residual_, //!< 原系统的真实残差。
                correction_, //!< 预条件残差。
                direction_; //!< 多项式递推的校正方向。

            /**
             * @brief 在矩阵设备建立迭代上下文与独立工作向量。
             * @param[in] matrix 输入 CSR 系数矩阵。
             * @pre 当前设备与矩阵设备一致。
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), residual_(matrix.rowCount()),
                correction_(matrix.rowCount()), direction_(matrix.rowCount()) {}
        };

        ChebyshevSolverOptions<T> options_; //!< 固定外层迭代配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 独占预条件组件。
        std::unique_ptr<State> state_; //!< 最近成功准备的迭代状态。
    };
} // namespace emberfield
