/**
 * @file include/Backend/Solver/Iterative/Cg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供使用固定预条件动作的共轭梯度求解器。
 *
 * @details setup 建立规范 CSR 快照、设备运算上下文、预条件状态及迭代向量。apply
 * 复制右端项和初始近似解，借出这些资源执行 Core 的 CG 递推，再写回近似解和真实残差报告。
 *
 * 调用方保证矩阵及预条件动作满足对称正定要求。同一矩阵可用已准备的实例顺序处理多个右端项。
 */
#pragma once
#include <Backend/Solver/Iterative/Solver.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Core/Algorithms/Solver/Cg.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>

namespace emberfield {
    /**
     * @brief 配置 CG 容差、迭代上限和真实残差刷新周期。
     * @code{.cpp}
     * CgOptions<double> options;
     * options.relativeTolerance_ = 1e-10;
     * @endcode
     */


    /**
     * @class emberfield::Cg
     * @brief 使用固定预条件动作求解对称正定系统。
     *
     * @details Cg 是 Backend 的求解入口。它将配置、已准备的系数矩阵和预条件状态
     * 保存在同一实例中，把每次求解的数值递推交给 Core 的 cg 算法。
     * 适用于同一稀疏矩阵反复求解不同右端项的场景。
     *
     * @par 数学契约
     * 系数矩阵须对称正定。预条件动作须固定、线性且对称正定。
     * 调用方负责保证这些条件。setup 检查矩阵为非空方阵，
     * 迭代中检测到非正曲率等情况时会进入数值终止检查。
     * 完成一次求解只能说明这次运行的结果，矩阵是否对称正定仍由调用方判定。
     *
     * @par 构造、准备与求解
     * 1. 构造时校验选项并取得预条件子的所有权。传入空指针时构造恒等预条件子，
     *    对应普通共轭梯度法。构造后的实例等待首次 setup。
     * 2. setup 先撤销旧的就绪状态，再基于新矩阵构造运算上下文和工作向量，
     *    并对快照执行预条件子 setup。这些操作成功后，实例进入就绪状态。
     * 3. apply 保存本次右端项和初值，借出原语接口及迭代向量给 Core。
     *    正常返回时更新调用方的解向量，并给出终止报告。下一次求解从调用方
     *    新提供的初值开始，可以直接沿用上一次写回的解作为初值。
     *
     * @par 资源所有权与复用边界
     * 运算上下文持有独立的规范 CSR 快照、CUDA 数学库资源和 SpMV 工作区。
     * 原矩阵在 setup 成功后可以释放。修改原矩阵的数值或稀疏结构后，
     * 要让改动参与求解，须重新 setup，以更新快照及矩阵相关的预条件状态。
     *
     * 工作区包含六个长度等于矩阵行数的向量，分别保存右端项、当前解、
     * 残差、预条件残差、搜索方向和矩阵向量乘积。这些向量由 Backend 持有，
     * apply 在同一矩阵上重复使用它们。六个向量的标量存储量随矩阵行数线性增长，
     * 矩阵快照、库工作区和预条件子另有各自的存储开销。
     *
     * @par 失败后如何使用
     * setup 失败后须重新成功调用 setup。apply 的迭代上限、递推中断和非有限数值
     * 通过报告返回，调用方应结合状态和真实残差判断输出能否用于下一步。
     * 调用 apply 前须同步对输入输出向量的外部访问。apply 同步返回，
     * 同一实例上的 setup、apply 和观察者替换均须串行。
     *
     * @tparam T 实数标量类型，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // matrix 是对称正定 CSR 矩阵。两个右端项和解向量均与矩阵同设备、等维。
     * // x 和 nextX 分别保存对应右端项的初始近似解。
     * emberfield::CgOptions<double> options;
     * options.relativeTolerance_ = 1e-10;
     * emberfield::Cg<double> solver(options);
     * solver.setup(matrix);
     * const auto first = solver.apply(rhs, x);
     * const auto second = solver.apply(nextRhs, nextX);
     * if (first.status_ == emberfield::SolveStatus::Converged && second.status_ == emberfield::SolveStatus::Converged)
     * {
     *     // 两个解均通过各自的真实残差检查。
     * }
     * @endcode
     *
     * @see emberfield::SolveResult
     * @see emberfield::algorithms::CgWorkspace
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Cg final : public Solver<T, I> {
    public:
        /*!
         * @brief 保存配置并接管预条件子，空指针表示恒等预条件。
         *
         * @details
         * 校验迭代预算、残差刷新周期和绝对及相对容限，然后接管预条件子。空指针时创建恒等预条件，后续执行普通共轭梯度法。
         *
         * 预条件子必须对单次求解提供固定的线性对称正定动作。构造仅确定配置，系数矩阵、预条件状态和设备工作区在 setup
         * 时准备。
         *
         * @throws std::invalid_argument 迭代上限、残差刷新周期或容限超出允许范围。
         *
         * @param[in] options 求解配置。
         * @param[in] preconditioner 可选的相容预条件子。
         * @pre 迭代数非负，刷新周期正，容差有限，0<=rtol<1，atol>=0。
         * @note 无返回值。
         * @code{.cpp}
         * Cg<double> solver(options, std::make_unique<Identity<double>>());
         * @endcode
         */
        explicit Cg(CgOptions<T> options = {}, std::unique_ptr<Preconditioner<T, I>> preconditioner = {}) :
            options_(options), preconditioner_(std::move(preconditioner)) {
            if (options.maxIterations_ < 0 || options.residualRefreshInterval_ < 1 ||
                !std::isfinite(options.relativeTolerance_) || options.relativeTolerance_ < 0 ||
                options.relativeTolerance_ >= 1 || !std::isfinite(options.absoluteTolerance_) ||
                options.absoluteTolerance_ < 0) {
                throw std::invalid_argument("Invalid CG options");
            }
            if (!preconditioner_) {
                preconditioner_ = std::make_unique<Identity<T, I>>();
            }
        }
        /*!
         * @brief 建立矩阵快照、运算上下文及预条件状态。
         *
         * @details
         * 先撤销已有就绪状态，再检查方阵并在矩阵设备创建规范快照和迭代工作向量。预条件子从这个快照建立自己的状态，保证它与迭代运算看到相同矩阵。
         *
         * 只有全部准备成功时才发布新状态。后续多个右端可共享同一套系数资源；原矩阵修改后需要显式重新准备。
         *
         * @throws std::invalid_argument 矩阵形状或预条件要求不满足。
         * @note 准备失败后须重新成功调用 setup。
         *
         * @param[in] matrix 非空有限值对称正定方阵。
         * @pre 设备可用，满足预条件子要求；正定性由调用方保证。
         * @code{.cpp}
         * solver.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::setup", emberfield::NvtxColor::Magenta);
            state_.reset();
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            preconditioner_->setup(next->context_.matrix());
            state_ = std::move(next);
        }
        /*!
         * @brief 从给定初值求解当前已准备的线性系统。
         *
         * @details 本函数针对最近一次成功 setup 保存的系数矩阵执行求解。
         *
         * @par 输入准备
         * 检查求解器是否就绪以及向量尺寸、设备是否相容。随后将右端项和初值
         * 分别复制到内部工作向量。即使 rhs 和 x 引用同一向量，迭代也使用各自的快照。
         *
         * @par 迭代与真实残差
         * 1. 计算初始真实残差 r=b-Ax 及右端项的二范数。初值已经满足阈值时，
         *    直接进入终止检查，报告零次迭代。迭代上限为零时也只检查初值。
         * 2. 对 r 应用预条件得到 z，利用 r 与 z 的内积计算方向更新所需的系数。
         *    记 rho 为 r 与 z 的内积。首步或刷新后取 p=z，其余步取
         *    p=z+beta*p，其中 beta 为当前 rho 与上一步 rho 的比值。
         * 3. 计算 q=A*p，检查 p 与 q 的内积。步长 alpha 为 rho 除以该内积。
         *    用 x=x+alpha*p 更新解，用 r=r-alpha*q 更新递推残差。
         *    如果相关标量非有限，或者预条件内积或曲率非正，进入终止检查。
         * 4. 当递推残差达到阈值，或步数达到刷新周期的倍数时，重算 b-Ax。
         *    真实残差有限且仍超出阈值时，用新残差重新开始搜索方向。
         * 5. 退出前再次计算真实残差。如果残差及右端项范数有限且残差满足阈值，
         *    最终状态为 Converged。如果它们出现非有限值，最终状态为 NonFinite。
         *    其余情况下保留迭代上限或递推失败等终止原因。
         *
         * @par 残差判据与零右端项
         * 真实残差是用当前解直接重算的 b-Ax。递推残差通过每步向量更新获得，
         * 浮点舍入会使两者逐渐偏离。候选收敛时再次计算真实残差，
         * 可避免直接用递推值判定收敛。相对容差按右端项二范数缩放，
         * 当右端项为零时，收敛阈值只取绝对容差。默认绝对容差为零，
         * 因此对零右端项使用默认配置时，真实残差必须为零才满足该阈值。
         *
         * @par 写回与观察回调
         * 正常返回时，将当前解复制回 x，保留原输出向量的存储。
         * 若安装了观察者，回调同步接收初始、逐步和终止的标量信息。
         * 逐步残差可能来自递推，确认是否收敛应使用返回报告中的最终状态和真实残差。
         *
         * @par 单步计算开销
         * 设 n 为矩阵行数，nnz 为快照的非零项数。普通迭代步包含一次稀疏矩阵向量乘、
         * 一次预条件动作及若干全长向量操作。按运算量计，除预条件动作外为 O(nnz+n)。
         * 每次真实残差刷新与终止检查另做一次稀疏矩阵向量乘，不计入上面的普通步。
         *
         * @param[in] rhs 右端项，向量长度等于系数矩阵的行数。
         * @param[in,out] x 输入为初始近似解，输出为当前解，长度须与 rhs 一致。
         * @pre 已成功调用 setup。rhs 和 x 与已准备的矩阵位于同一 CUDA 设备，
         * 调用方已同步对两个向量的外部访问。
         * 系数矩阵与所选预条件动作满足 CG 的数学契约。
         * @return 求解状态、迭代次数及最终真实残差。初值满足阈值时迭代次数为零。
         * 右端项二范数为零时，结果中的相对残差取绝对残差的值。
         * @throws std::logic_error 求解器尚未成功完成 setup，此时尚未开始写回 x。
         * @throws std::invalid_argument 向量长度或 CUDA 设备不匹配，此时尚未开始写回 x。
         * @note 计算阶段抛出的异常会向调用方传播，计算尚未完成时不会进入最后的写回。
         * @note 本函数同步返回，并复用 setup 准备的迭代向量。
         * @warning 达到迭代上限或发生递推中断时，写回的仍是当前近似解。
         * 使用 x 作为收敛解前，应检查结果中的终止状态。
         *
         * @code{.cpp}
         * // solver 已完成 setup，rhs 和 x 与矩阵尺寸及设备匹配。
         * const auto result = solver.apply(rhs, x);
         * if (result.status_ == emberfield::SolveStatus::Converged) {
         *     // 使用满足残差阈值的 x。
         * }
         * else if (result.status_ == emberfield::SolveStatus::MaxIterations) {
         *     // 保留 x 作为近似解，结合 residualNorm_ 判断后续处理。
         * }
         * else {
         *     // 检查矩阵、预条件动作和输入数值是否满足求解契约。
         * }
         * @endcode
         *
         * @see emberfield::SolveStatus
         */
        SolveResult<T> apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Cg::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("CG requires setup");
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
         * @struct emberfield::Cg::State
         * @brief 持有矩阵快照和 CG 工作区。
         * @code{.cpp}
         * State state(matrix);
         * @endcode
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 矩阵快照和可复用库资源。
            Vector<T> rhs_, //!< 右端项的内部副本。
                x_; //!< 当前近似解。
            Vector<T> r_, //!< 当前残差。
                z_, //!< 预条件残差。
                p_, //!< 搜索方向。
                product_; //!< 系数矩阵作用于搜索方向的结果。
            /*!
             * @brief 在当前设备分配缓存。
             * @param[in] matrix 系数矩阵。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * State state(matrix);
             * @endcode
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
                z_(matrix.rowCount()), p_(matrix.rowCount()), product_(matrix.rowCount()) {}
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
            return algorithms::cg(options_, operations, *preconditioner_,
                                  algorithms::CgWorkspace<T>{s.rhs_, s.x_, s.r_, s.z_, s.p_, s.product_}, observe);
        }
        CgOptions<T> options_; //!< 固定求解配置。
        std::unique_ptr<Preconditioner<T, I>> preconditioner_; //!< 独占可注入预条件组件。
        std::unique_ptr<State> state_; //!< 当前成功 setup 对应的状态。
    };
} // namespace emberfield
