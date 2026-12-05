/**
 * @file include/Backend/Solver/Shared/PreconditionerSmoothing.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理单层预条件子的前后平滑器工厂与执行资源。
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
     * @brief 为单层预条件子独立配置前、后平滑。
     *
     * @details 每个启用工厂应创建新的未准备组件，由预条件子的 setup 负责准备。
     * 空工厂表示恒等平滑，直接省略该阶段。次数为零时同样省略该阶段，工厂不会被调用。
     * 工厂捕获的引用须覆盖所有使用该工厂的 setup。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 索引类型。
     */
    template <linalg::Scalar T, CsrIndex I = int>
    struct PreconditionerSmootherFactories {
        using Factory = std::function<std::unique_ptr<Smoother<T, I>>()>;
        Factory pre_; //!< 前平滑器工厂。
        Factory post_; //!< 后平滑器工厂。
        std::size_t preApplications_{1}; //!< 每次校正调用前平滑器的次数。
        std::size_t postApplications_{1}; //!< 每次校正调用后平滑器的次数。
    };
} // namespace emberfield

namespace emberfield::iteration {
    /**
     * @class emberfield::iteration::PreconditionerSmoothing
     * @brief 持有单层前后平滑的矩阵计划、组件及工作区。
     *
     * @details 调用方在 setup 中构造候选资源，原预条件状态构建成功后一起提交。
     * 两个阶段均为恒等或停用时，调用方直接执行原校正路径。
     * 已启用阶段使用同一个持久化规范矩阵准备组件，其寿命覆盖两个平滑器。
     * 每次应用暂存右端和结果，因此输入和输出可以借用同一个外部向量。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 索引类型。
     */
    template <linalg::Scalar T, CsrIndex I>
    class PreconditionerSmoothing {
    public:
        /*!
         * @brief 在矩阵设备上分配和准备候选阶段。
         * @param[in] matrix 预条件子所用的非空 CSR 方阵。
         * @param[in] factories 前后平滑器的工厂及调用次数。
         * @return 候选资源，两个阶段均省略时为空。
         * @throws std::invalid_argument 已启用的工厂返回空指针或矩阵验证失败。
         * @note 工厂、组件准备或工作区分配的异常直接传播。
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
         * @brief 借出已准备资源，执行前后平滑与原动作的组合。
         * @tparam Correct 接收右端和输出向量的原预条件动作。
         * @param[in] rhs 调用方的输入残差或右端。
         * @param[out] x 调用方已有分配的校正向量。
         * @param[in,out] correct 原预条件动作。
         * @throws std::invalid_argument 向量尺寸或设备不匹配。
         * @note 组合成功后才开始复制结果到调用方。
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

        PreconditionerSmoothing(const CsrMatrix<T, I>& matrix, const PreconditionerSmootherFactories<T, I>& factories) :
            context_(matrix), preApplications_(factories.preApplications_),
            postApplications_(factories.postApplications_), pre_(makeSmoother(factories.pre_, preApplications_)),
            post_(makeSmoother(factories.post_, postApplications_)), rhs_(matrix.rowCount()),
            solution_(matrix.rowCount()), residual_(pre_ ? matrix.rowCount() : 0),
            delta_(pre_ ? matrix.rowCount() : 0) {}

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
