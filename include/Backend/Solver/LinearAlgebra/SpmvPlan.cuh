/**
 * @file include/Backend/Solver/LinearAlgebra/SpmvPlan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立依附于共享规范快照的可复用 CSR 乘法计划。
 *
 * @details 计划保持矩阵快照和设备描述符有效，乘法阶段重绑输入输出向量到既有描述符。Core 管理库句柄、描述符和工作区。
 *
 * 每份计划的可写执行资源独立。同一实例的运算须串行，矩阵变化时通过新快照重新构造。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Core/Operators/Sparse/SpmvResources.cuh>
/**
 * @brief 线性代数内部可复用稀疏执行组件。 */
namespace emberfield::linalg::detail {
    /**
     * @class emberfield::linalg::detail::SpmvPlan
     * @brief 独占描述符及工作区，拥有矩阵快照；同实例不可并发。
     * @tparam T Scalar精度。
     * @tparam I CSR索引。
     *
     * @par 准备与复用
     * 持有规范矩阵快照，准备描述符、占位向量及工作区。重复乘法重新绑定向量地址。view
     * 借用计划内资源，生命周期由计划决定。
     *
     * @par 并发限制
     * 同一实例的描述符绑定会变化，必须串行访问。输出与输入须按接口约束保持独立。矩阵变化时重新准备对应快照和计划。
     *
     * @par 使用示例
     * @code{.cpp}
     * SpmvPlan<double, int> plan(freezeCanonical(matrix));
     * plan.multiply(x, y);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    class SpmvPlan {
    public:
        /*!
         * @brief 建立一次库资源。
         *
         * @details
         * 接管一份共享规范快照，按其维度和设备创建专用乘法资源。非空模式在构造期间完成稀疏和向量描述符的设置，并确定工作区容量。
         *
         * 计划通过快照保持矩阵存储有效，每个实例独立持有可写描述符和工作区。构造成功后可连续调用
         * multiply，无需为同一矩阵重复建立资源。
         *
         * @throws std::length_error 矩阵维度超过数学库接口范围。
         *
         * @param[in] snapshot 规范有限快照。
         * @pre 设备可用、尺寸不超INT_MAX。
         * @note 无，资源异常传播。
         * @code{.cpp}
         * SpmvPlan<double, int> p(frozen);
         * @endcode
         */
        explicit SpmvPlan(CanonicalCsrSnapshot<T, I> snapshot) {
            operators::detail::librarySize(snapshot.matrix().rowCount());
            operators::detail::librarySize(snapshot.matrix().columnCount());
            OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(std::move(snapshot));
        }
        /*!
         * @brief 在所属设备释放资源，无参数无前提。
         * @note 无，不抛异常。
         * @code{.cpp}
         * {
         *     SpmvPlan<double, int> p(frozen);
         * }
         * @endcode
         */
        ~SpmvPlan() noexcept = default;
        SpmvPlan(const SpmvPlan&) = delete; //!< 不复制可变执行状态。
        SpmvPlan& operator=(const SpmvPlan&) = delete; //!< 不复制可变执行状态。
        /*!
         * @brief 获取只读矩阵，无参数无前提。
         * @return 借用矩阵。
         * @code{.cpp}
         * auto& a = plan.matrix();
         * @endcode
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return impl_->snapshot_.matrix(); }
        /*!
         * @brief 借用计划执行资源。无参数。
         * @pre 计划存活且串行调用。
         * @return 不拥有的资源视图。
         * @code{.cpp}
         * auto borrowed = plan.view();
         * @endcode
         */
        execution::SparseView<T, I> view() const noexcept { return impl_->resources_.view(); }
        /*!
         * @brief 同步计算y=A*x，热身后无新描述符或工作区分配。
         *
         * @details
         * 使用计划持有的矩阵和工作区做一次同步乘法。按本次向量地址重绑输入输出描述符，结果为矩阵与输入相乘。空模式按零矩阵处理。
         *
         * 调用方在同一实例中串行执行，保持输入与输出为独立的设备全局存储。返回成功后结果可用于下一项计算。
         *
         * @throws std::invalid_argument 向量长度、设备、存储或别名检查失败。
         * @throws std::runtime_error cuSPARSE 操作失败。
         *
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 同设备global、形状匹配且不别名，外部访问已完成。
         * @note 无；参数错误invalid_argument，CUDA/库错误传播，执行失败应丢弃计划与本次输出。
         * @code{.cpp}
         * plan.multiply(x, y);
         * @endcode
         */
        void multiply(const Vector<T>& x, Vector<T>& y) { operators::multiply(view(), x, y); }

    private:
        struct Impl {
            explicit Impl(CanonicalCsrSnapshot<T, I> snapshot) :
                snapshot_(std::move(snapshot)), resources_(snapshot_.matrix()) {}

            CanonicalCsrSnapshot<T, I> snapshot_;
            operators::SpmvResources<T, I> resources_;
        };
        std::unique_ptr<Impl> impl_; //!< 独占可变资源。
    };
} // namespace emberfield::linalg::detail
