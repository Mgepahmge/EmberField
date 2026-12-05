/**
 * @file include/Backend/Solver/Shared/PreconditionerSmoothing.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备并复用单层预条件子的前后平滑资源。
 *
 * @details 工厂分别选择前后阶段，资源所有者负责绑定同一规范矩阵、暂存输入，并把计算顺序交给 Core。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/SmoothedCorrection.cuh>
#include <functional>
#include <memory>

namespace emberfield {
    /**
     * @struct emberfield::PreconditionerSmootherFactories
     * @brief 独立指定单层预条件子的前、后平滑器及调用次数。
     *
     * @details 每个启用工厂应返回尚未 setup 的独占组件。空工厂表示恒等平滑，空工厂和零次数
     * 都令对应阶段省略。正次数表示每次预条件应用对该组件调用 apply() 的次数，各次调用共用该阶段已准备的实例。
     * 工厂捕获的外部引用须覆盖所有调用该工厂的 setup()。
     *
     * @tparam T 系数及向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 只配置后平滑。一次预条件应用调用后平滑两次，每次执行工厂配置中的一次 Jacobi 扫描。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     *
     * void applyWithPostSmoothing(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     const emberfield::JacobiSmrOptions<double> options{1, 0.75};
     *     emberfield::PreconditionerSmootherFactories<double> factories;
     *     factories.postApplications_ = 2;
     *     factories.post_ = [options] {
     *         return std::make_unique<emberfield::Jacobi<double>>(options);
     *     };
     *     emberfield::Identity<double> action(std::move(factories));
     *     action.setup(matrix);
     *     action.apply(rhs, x);
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    struct PreconditionerSmootherFactories {
        using Factory = std::function<std::unique_ptr<Smoother<T, I>>()>; //!< 返回待准备的独占组件。
        Factory pre_; //!< 前平滑器工厂。
        Factory post_; //!< 后平滑器工厂。
        std::size_t preApplications_{1}; //!< 每次校正调用前平滑器的次数。
        std::size_t postApplications_{1}; //!< 每次校正调用后平滑器的次数。
    };
} // namespace emberfield

namespace emberfield::iteration {
    /**
     * @class emberfield::iteration::PreconditionerSmoothing
     * @brief 持有前后阶段及其复用的矩阵计划和工作向量。
     *
     * @details prepare() 在矩阵设备建立规范上下文，并为各个启用阶段新建并准备平滑器。
     * 上下文中的快照在对应平滑器销毁前保持有效。若前后均省略，则返回空资源，由调用方直接执行原动作。
     * 每次应用保存外部右端，Core 从零进行前平滑，再在剩余残差上计算原动作的增量。
     * 后平滑沿用已有校正及原右端。只有启用前阶段时才分配剩余残差和增量向量。
     *
     * @par 所有权与失败边界
     * 预条件子将候选阶段与自己的候选状态配套提交。任一工厂或准备步骤失败时，
     * 候选中已构建的资源自动释放。应用阶段输入和输出可以引用同一向量，计算完成后才开始写回。
     * 暂存与工作区由本对象持有，同一实例应串行调用。
     *
     * @tparam T 系数及向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 利用恒等原动作与一次后平滑演示借用接口。矩阵、rhs 和 x 同设备且尺寸匹配。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     *
     * void applyPreparedSmoothing(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::PreconditionerSmootherFactories<double> factories;
     *     factories.post_ = [] {
     *         return std::make_unique<emberfield::Jacobi<double>>();
     *     };
     *     auto smoothing = emberfield::iteration::PreconditionerSmoothing<double, int>::prepare(matrix, factories);
     *     auto correct = [](const emberfield::Vector<double>& in, emberfield::Vector<double>& out) {
     *         out.copyDataFrom(in);
     *     };
     *     if (smoothing) {
     *         smoothing->apply(rhs, x, correct);
     *     }
     *     else {
     *         correct(rhs, x);
     *     }
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    class PreconditionerSmoothing {
    public:
        /*!
         * @brief 建立可随预条件候选状态提交的阶段资源。
         *
         * @details 检查工厂与调用次数。两个阶段均省略时直接返回空指针。
         * 存在启用阶段时检查矩阵形状，在其设备准备规范上下文、组件及所需向量。
         *
         * @param[in] matrix 启用阶段时借用的有限非空 CSR 方阵。
         * @param[in] factories 本次准备要调用的工厂和各阶段调用次数。
         * @pre 矩阵的外部写入已完成。
         * @return 独占的候选资源，全部省略时为空。
         * @throws std::invalid_argument 启用工厂返回空指针，或矩阵不满足准备条件。
         * @note 工厂、组件准备、设备和分配异常直接传播。
         */
        static std::unique_ptr<PreconditionerSmoothing>
        prepare(const CsrMatrix<T, I>& matrix, const PreconditionerSmootherFactories<T, I>& factories) {
            if ((!factories.pre_ || !factories.preApplications_) &&
                (!factories.post_ || !factories.postApplications_)) {
                return {};
            }
            validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            return std::unique_ptr<PreconditionerSmoothing>(new PreconditionerSmoothing(matrix, factories));
        }

        /*!
         * @brief 复用已准备资源完成原动作和前后平滑的组合。
         *
         * @details 暂存 rhs 后在所属设备调用 Core。原动作接收前平滑后的剩余残差，
         * 前阶段省略时接收原始右端。原动作须覆盖其输出。前后平滑均成功完成后才开始把校正写回 x。
         *
         * @tparam Correct 以只读右端和可写校正为参数的原预条件动作。
         * @param[in] rhs 外部右端，可与 x 引用同一向量。
         * @param[out] x 已分配的输出校正向量。
         * @param[in,out] correct 在本次调用期间借用的动作，可复用自己的内部缓存。
         * @pre 向量与矩阵等阶同设备，实例串行使用且冲突的外部异步访问已结束。
         * @throws std::invalid_argument 向量尺寸或设备不匹配。
         * @note 算法、组件和复制异常直接传播，内部缓存可在失败前更新。
         */
        template <class Correct>
            requires std::invocable<Correct&, const Vector<T>&, Vector<T>&>
        void apply(const Vector<T>& rhs, Vector<T>& x, Correct&& correct) {
            validateVectors(rhs_.size(), rhs_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(rhs_.deviceId());
            rhs_.copyDataFrom(rhs);
            auto operations = context_.operations();
            algorithms::smoothedCorrection(operations, pre_.get(), preApplications_, post_.get(), postApplications_,
                                           correct, rhs_, solution_, residual_, delta_);
            x.copyDataFrom(solution_);
        }

    private:
        using Factory = typename PreconditionerSmootherFactories<T, I>::Factory;

        /*!
         * @brief 在所属设备建立规范上下文、启用的阶段和工作向量。
         * @param[in] matrix 本次准备的系数矩阵。
         * @param[in] factories 本次借用的工厂和调用次数。
         * @pre 当前设备与系数矩阵设备一致，至少有一个启用阶段。
         * @note 构造失败自动清理候选资源。
         */
        PreconditionerSmoothing(const CsrMatrix<T, I>& matrix, const PreconditionerSmootherFactories<T, I>& factories) :
            context_(matrix), preApplications_(factories.preApplications_),
            postApplications_(factories.postApplications_), pre_(makeSmoother(factories.pre_, preApplications_)),
            post_(makeSmoother(factories.post_, postApplications_)), rhs_(matrix.rowCount()),
            solution_(matrix.rowCount()), residual_(pre_ ? matrix.rowCount() : 0),
            delta_(pre_ ? matrix.rowCount() : 0) {}

        /*!
         * @brief 构造一个阶段并用持有的规范快照准备。
         * @param[in] factory 阶段工厂，可为空。
         * @param[in] applications 每次校正中的阶段调用次数。
         * @return 已准备的独占组件，省略阶段时为空。
         * @throws std::invalid_argument 启用工厂返回空指针。
         * @note 工厂及组件 setup 的异常向上层传播。
         */
        std::unique_ptr<Smoother<T, I>> makeSmoother(const Factory& factory, std::size_t applications) {
            if (!factory || !applications) {
                return {};
            }
            auto smoother = factory();
            if (!smoother) {
                throw std::invalid_argument("Preconditioner smoother factory returned null");
            }
            smoother->setup(context_.matrix());
            return smoother;
        }

        linalg::IterationContext<T, I> context_; //!< 所有阶段共用的规范矩阵及残差计划。
        std::size_t preApplications_; //!< 前平滑调用次数。
        std::size_t postApplications_; //!< 后平滑调用次数。
        std::unique_ptr<Smoother<T, I>> pre_; //!< 已准备的前平滑器。
        std::unique_ptr<Smoother<T, I>> post_; //!< 已准备的后平滑器。
        Vector<T> rhs_; //!< 外部右端的设备副本。
        Vector<T> solution_; //!< 当前校正。
        Vector<T> residual_; //!< 前平滑后的剩余残差。
        Vector<T> delta_; //!< 原动作的增量。
    };
} // namespace emberfield::iteration
