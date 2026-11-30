/**
 * @file include/Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 发布独立的只读规范 CSR 快照。
 *
 * @details
 * 导入流程根据来源矩阵建立无可写别名的规范存储，检查全部系数有限后将候选发布为共享只读对象。共享方可基于同一快照建立独立
 * SpMV 资源。
 *
 * 快照复制共享存储所有权，原始矩阵修改只影响原矩阵。调用方通过重新导入发布包含新数据的快照。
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
     * @brief 导入独立规范快照，只有成功规范化及有限校验后才发布。
     *
     * @details 在来源设备上建立规范 CSR
     * 候选，按稀疏坐标归并重复项并检查规范化后的全部数值。有效候选以只读矩阵发布，可供不同求解资源共享。
     *
     * 调用过程中借用原矩阵，成功后快照与原矩阵独立。后续修改原矩阵不会更新快照，调用者须重新导入才能反映新的系数。
     *
     * @throws std::invalid_argument 输入无法规范化或候选矩阵含非有限系数。
     *
     * @tparam T Scalar精度。
     * @tparam I CSR索引。
     * @param[in] matrix 合法通用CSR。
     * @pre 调用期间输入无并发写。
     * @return 独立只读快照，原输入随后可销毁或修改。
     * @code{.cpp}
     * auto frozen = freezeCanonical(matrix);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CanonicalCsrSnapshot<T, I> freezeCanonical(const CsrMatrix<T, I>& matrix);
    /**
     * @class emberfield::linalg::detail::CanonicalCsrSnapshot
     * @brief 多消费者共享只读拥有的CSR，复制不复制数组。
     * @tparam T Scalar精度。
     * @tparam I CSR索引。
     * @code{.cpp}
     * auto frozen = freezeCanonical(matrix);
     * auto shared = frozen;
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    class CanonicalCsrSnapshot {
    public:
        /*!
         * @brief 读取拥有的矩阵，无参数无额外约束。
         * @return 只读借用，生命周期由快照覆盖。
         * @code{.cpp}
         * auto& matrix = frozen.matrix();
         * @endcode
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return *matrix_; }

    private:
        friend CanonicalCsrSnapshot<T, I> freezeCanonical<T, I>(const CsrMatrix<T, I>&);
        /*!
         * @brief 接管已检查候选。
         * @param[in] matrix 独占候选。
         * @pre 无外泄写别名且规范有限。
         * @return 无。
         * @code{.cpp}
         * CanonicalCsrSnapshot next(std::move(matrix));
         * @endcode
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
