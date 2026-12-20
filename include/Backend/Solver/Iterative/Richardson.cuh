/**
 * @file include/Backend/Solver/Iterative/Richardson.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供预条件 Richardson的 Backend 求解入口。
 *
 * @details 求解器负责矩阵与预条件资源的准备和复用，Core 负责数值迭代及终止报告。
 */
#pragma once
#include <Backend/Solver/Iterative/Options.cuh>
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Core/Algorithms/Solver/Richardson.cuh>

namespace emberfield {
    /**
     * @class emberfield::Richardson
     * @brief 用独占预条件组件及复用的设备资源执行预条件 Richardson。
     *
     * @details 求解器持有 RichardsonSolverOptions 和一个预条件子。构造时未提供组件则创建 Identity。
     * setup() 在矩阵所属设备准备规范 CSR、稀疏乘法与向量运算资源，再为同一矩阵准备预条件子。
     * 同一系数矩阵的多个右端可复用成功准备的资源。原矩阵在准备返回后可释放。
     * 矩阵结构或数值改变后须重新准备。
     *
     * @par 输入矩阵与数值契约
     * 输入须为有限系数的非空 CSR 方阵。收敛性取决于矩阵、预条件动作和外层权重。对固定线性动作 B，收敛要求迭代矩阵 I -
     * omega*B*A 的谱半径小于 1。正权重是构造约束。
     *
     * @par 迭代与终止
     * 每轮把真实残差交给预条件子生成增量，乘以外层权重后累加到近似解，再重算真实残差。初始、迭代及最终事件都使用真实残差。
     * 停止阈值取绝对容差与相对容差乘以右端二范数两者中的较大值。
     * 预算为零时只评估初值。此路径按真实残差返回 Converged、MaxIterations 或 NonFinite。
     *
     * @par 生命周期与失败边界
     * setup() 开始时释放旧求解工作区，失败后须重新成功准备才能调用 apply()。
     * apply() 暂存右端与已初始化的近似解，支持输入和输出为同一向量。
     * 正常返回时写回终止近似解，并由报告区分收敛、预算耗尽和数值失败。设备与组件异常向外传播。
     * 同一实例上的调用须串行进行。
     *
     * @tparam T 系数及向量精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型。
     *
     * @par 使用示例
     * matrix 满足本求解器及所选预条件子的条件。rhs 和 x 与矩阵同设备、等长，x 保存初值。
     * 示例给出独立的求解配置和预条件组件，由求解器负责准备组件。
     * @code{.cpp}
     * #include <Backend/Solver/Iterative/Richardson.cuh>
     * #include <Backend/Solver/Preconditioner/Jacobi.cuh>
     * #include <memory>
     *
     * bool solveWithRichardson(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::RichardsonSolverOptions<double> options;
     *     options.maxIterations_ = 200;
     *     options.relativeTolerance_ = 1e-8;
     *     options.omega_ = 0.8;
     *     auto preconditioner = std::make_unique<emberfield::JacobiPreconditioner<double>>();
     *     emberfield::Richardson<double> solver(options, std::move(preconditioner));
     *     solver.setup(matrix);
     *
     *     const auto report = solver.apply(rhs, x);
     *     return report.status_ == emberfield::SolveStatus::Converged;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Richardson final : public Solver<T, I> {
    public:
        /*!
         * @brief 保存外层选项并接管预条件子。
         *
         * @details 构造检查非负迭代预算、有限且处于 [0, 1) 的相对容差及有限非负的绝对容差。
         * omega_ 须为有限正数。 传入空指针时创建 Identity。矩阵相关准备在 setup 中执行。
         *
         * @param[in] options 求解预算、停止阈值及算法专用参数。
         * @param[in] preconditioner 待接管的预条件子，允许为空。
         * @throws std::invalid_argument 求解参数超出有效范围。
         * @note 默认预条件子的构造异常向调用方传播。
         */
        explicit Richardson(RichardsonSolverOptions<T> options = {},
                            std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            if (options.maxIterations_ < 0 || !std::isfinite(options.relativeTolerance_) ||
                options.relativeTolerance_ < 0 || options.relativeTolerance_ >= 1 ||
                !std::isfinite(options.absoluteTolerance_) || options.absoluteTolerance_ < 0 ||
                !std::isfinite(options.omega_) || options.omega_ <= 0) {
                throw std::invalid_argument("Invalid Richardson options");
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
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Richardson::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }

        /*!
         * @brief 从调用方的初值执行一次预条件 Richardson求解。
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
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Richardson::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Richardson requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto ops = s.context_.operations();
            auto notify = [this](const IterationInfo<T>& info) noexcept { this->notifyIteration(info); };
            const auto result = algorithms::richardson(
                options_.maxIterations_, options_.relativeTolerance_, options_.absoluteTolerance_, options_.omega_, ops,
                *preconditioner_, s.rhs_, s.x_, s.residual_, s.correction_, notify);
            x.copyDataFrom(s.x_);
            return result;
        }

    private:
        /**
         * @struct emberfield::Richardson::State
         * @brief 持有当前规范矩阵的迭代上下文及右端、近似解、残差和校正向量。
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 系数快照及设备运算资源。
            Vector<T> rhs_, x_, residual_, correction_; //!< 当前求解使用的独占工作向量。

            /**
             * @brief 在矩阵设备建立迭代上下文与四个独立向量。
             * @param[in] matrix 输入 CSR 系数矩阵。
             * @pre 当前设备与矩阵设备一致。
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), residual_(matrix.rowCount()),
                correction_(matrix.rowCount()) {}
        };

        RichardsonSolverOptions<T> options_; //!< 固定外层迭代配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 独占预条件组件。
        std::unique_ptr<State> state_; //!< 最近成功准备的迭代状态。
    };
} // namespace emberfield
