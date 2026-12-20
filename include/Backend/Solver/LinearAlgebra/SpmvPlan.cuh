/**
 * @file include/Backend/Solver/LinearAlgebra/SpmvPlan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 持有可复用的 CSR 向量乘法计划。
 *
 * @details 计划共同拥有规范矩阵，并独占对应设备上的描述符、句柄与暂存。Core 执行输入输出绑定及乘法。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Core/Operators/Sparse/SpmvResources.cuh>

/**
 * @brief 线性代数内部可复用稀疏执行组件。 */
namespace emberfield::linalg::detail {
    /**
     * @class emberfield::linalg::detail::SpmvPlan
     * @brief 为同一份规范 CSR 快照准备可重复使用的 SpMV 资源。
     *
     * @details 构造先检查矩阵行列数，再进入其分配设备创建 Core 资源。计划复制或接管快照的共享所有权。
     * 内部先保存快照，再从其矩阵建立描述符，析构按相反顺序释放。多个计划可以共同持有快照，
     * 每个计划仍有自己的可变执行资源。
     *
     * @par 复用与借用
     * multiply() 允许每次更换输入输出分配，只要向量尺寸、设备及存储类型匹配。计算时重绑向量地址，
     * 复用矩阵描述符和工作区。零条目路径直接清零输出。同一计划须串行使用，因为向量描述符会被修改。
     * view() 借出的资源在计划存活期间有效，来源矩阵变化后应为新快照另建计划。
     *
     * @tparam T 矩阵与向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Solver/LinearAlgebra/SpmvPlan.cuh>
     *
     * void multiplyTwoVectors(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& first, const emberfield::Vector<double>& second,
     *     emberfield::Vector<double>& firstProduct, emberfield::Vector<double>& secondProduct) {
     *     auto snapshot = emberfield::linalg::detail::freezeCanonical(matrix);
     *     emberfield::linalg::detail::SpmvPlan<double, int> plan(snapshot);
     *     plan.multiply(first, firstProduct);
     *     plan.multiply(second, secondProduct);
     * }
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    class SpmvPlan {
    public:
        /*!
         * @brief 在快照设备建立 SpMV 计划。
         * @details 保存快照后创建借用其底层 CSR 的资源。构造失败时，已建立的成员自动释放。
         * @param[in] snapshot 按值接收的有效规范快照。
         * @throws std::length_error 行列数超出计算库尺寸范围。
         * @throws CudaError 设备切换、查询或分配失败。
         * @throws std::runtime_error cuSPARSE 资源建立或暂存查询失败。
         */
        explicit SpmvPlan(CanonicalCsrSnapshot<T, I> snapshot) {
            operators::detail::librarySize(snapshot.matrix().rowCount());
            operators::detail::librarySize(snapshot.matrix().columnCount());
            OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(std::move(snapshot));
        }

        /*!
         * @brief 释放执行计划，然后释放所持矩阵快照。
         */
        ~SpmvPlan() noexcept = default;
        SpmvPlan(const SpmvPlan&) = delete; //!< 不复制可变执行状态。
        SpmvPlan& operator=(const SpmvPlan&) = delete; //!< 不复制可变执行状态。

        /*!
         * @brief 借用乘法所绑定的只读矩阵。
         * @return 规范快照内的矩阵引用。
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return impl_->snapshot_.matrix(); }

        /*!
         * @brief 取得可供 Core 运算借用的稀疏计划。
         * @return 借用矩阵、句柄、描述符及暂存的视图，有效期受计划所有者约束。
         */
        execution::SparseView<T, I> view() const noexcept { return impl_->resources_.view(); }

        /*!
         * @brief 同步计算 A*x 并覆盖目标向量。
         * @details 形状与设备检查通过后，按本次向量地址重绑描述符，复用已准备的乘法暂存。
         * 空模式直接清零 y。运算已启动后发生异常时，y 可能已经更新。
         * @param[in] x 全局存储的输入，长度等于列数。
         * @param[out] y 全局存储的输出，长度等于行数。
         * @pre 非空向量属于计划设备。输入输出独立，外部冲突操作已结束。
         * @throws std::invalid_argument 尺寸、设备、存储或别名不匹配。
         * @throws CudaError 设备切换或清零失败。
         * @throws std::runtime_error 描述符重绑、乘法或同步失败。
         */
        void multiply(const Vector<T>& x, Vector<T>& y) { operators::multiply(view(), x, y); }

    private:
        /*!
         * @struct emberfield::linalg::detail::SpmvPlan::Impl
         * @brief 按依赖顺序持有规范矩阵和 SpMV 资源。
         */
        struct Impl {
            /*!
             * @brief 先保存快照，再借出矩阵构造资源。
             * @param[in] snapshot 待持有的规范快照。
             * @pre 当前设备与矩阵设备一致。
             */
            explicit Impl(CanonicalCsrSnapshot<T, I> snapshot) :
                snapshot_(std::move(snapshot)), resources_(snapshot_.matrix()) {}

            CanonicalCsrSnapshot<T, I> snapshot_; //!< 延长描述符绑定的矩阵存储的寿命。
            operators::SpmvResources<T, I> resources_; //!< 独占设备执行资源。
        };

        std::unique_ptr<Impl> impl_; //!< 独占可变资源。
    };
} // namespace emberfield::linalg::detail
