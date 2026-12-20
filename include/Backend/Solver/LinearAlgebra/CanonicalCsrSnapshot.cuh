/**
 * @file include/Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理可供多个消费者共享的规范 CSR 快照。
 *
 * @details freezeCanonical 在源设备生成独立矩阵，检查规范化后的数值，再交给只读所有者。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/Operations.cuh>
#include <memory>

/**
 * @brief 线性代数内部不可变矩阵导入与拥有语义。 */
namespace emberfield::linalg::detail {
    template <Scalar T, CsrIndex I>
    class CanonicalCsrSnapshot;
    /*!
     * @brief 在源矩阵设备建立独立的规范快照。
     *
     * @details 进入源矩阵设备，调用 Core 生成排序且已归并重复项的 CSR，再检查归并后系数是否有限。
     * 只有候选通过检查才建立共享所有权。原矩阵可在函数成功返回后释放或更新。
     *
     * @tparam T 系数精度。
     * @tparam I CSR 索引类型。
     * @param[in] matrix 提供结构与系数的矩阵。
     * @pre 源矩阵的外部写入已完成。
     * @return 共同拥有规范矩阵的快照。
     * @throws std::invalid_argument 规范化后的系数含 NaN 或无穷大，或输入违反规范化条件。
     * @throws std::length_error 输入超出规范化支持的容量。
     * @note 设备操作及分配错误向调用方传播，候选资源由局部对象清理。
     */
    template <Scalar T, CsrIndex I>
    CanonicalCsrSnapshot<T, I> freezeCanonical(const CsrMatrix<T, I>& matrix);

    /**
     * @class emberfield::linalg::detail::CanonicalCsrSnapshot
     * @brief 共同持有一份独立的只读规范矩阵。
     *
     * @details 使用 freezeCanonical() 从来源生成快照。多个 SpMV 计划或局部块组件可以复制快照
     * 来分别持有同一矩阵。复制只共享所有权。矩阵数据与来源分配独立，来源上的后续修改不会更新快照。
     * 矩阵系数或结构变化时重新创建快照，并为新快照准备相关计划。
     *
     * @par 借用和失效
     * matrix() 返回常量引用。在持有者有效且至少有一份快照存活期间可使用关联矩阵。
     * 传入计划后，计划自行持有该快照。应在移动后的对象重新赋值后再对它调用 matrix()。
     *
     * @tparam T 矩阵系数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
     *
     * bool shareCanonicalMatrix(const emberfield::CsrMatrix<double>& matrix) {
     *     auto snapshot = emberfield::linalg::detail::freezeCanonical(matrix);
     *     const auto consumer = snapshot;
     *     return &consumer.matrix() == &snapshot.matrix();
     * }
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    class CanonicalCsrSnapshot {
    public:
        /*!
         * @brief 借用快照持有的规范矩阵。
         * @return 只读矩阵引用，至少一份快照存活期间有效。
         * @pre 当前对象持有矩阵。
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return *matrix_; }

    private:
        friend CanonicalCsrSnapshot<T, I> freezeCanonical<T, I>(const CsrMatrix<T, I>&);

        /*!
         * @brief 接管已完成校验的矩阵分配。
         * @param[in] matrix 按值接收的规范 CSR，所有权转入共享对象。
         * @throws std::bad_alloc 创建共享对象失败。
         */
        explicit CanonicalCsrSnapshot(CsrMatrix<T, I> matrix) :
            matrix_(std::make_shared<const CsrMatrix<T, I>>(std::move(matrix))) {}

        std::shared_ptr<const CsrMatrix<T, I>> matrix_; //!< 只读共同拥有者；无空默认状态。
    };

    template <Scalar T, CsrIndex I>
    CanonicalCsrSnapshot<T, I> freezeCanonical(const CsrMatrix<T, I>& matrix) {
        OperationScope scope(matrix.rowOffsets().deviceId());
        auto candidate = canonical<I>(matrix);
        if (!finiteValues(candidate.nonZeroCount(), candidate.deviceValues())) {
            throw std::invalid_argument("Matrix contains nonfinite entries");
        }
        return CanonicalCsrSnapshot<T, I>(std::move(candidate));
    }
} // namespace emberfield::linalg::detail
