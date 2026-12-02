/**
 * @file include/Backend/Solver/Shared/KrylovWorkspace.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理平滑和求解共用的 Krylov 执行上下文及工作向量。
 * @details 持有矩阵快照和设备缓冲。Core 算法只在调用期间借用这些资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Core/Algorithms/Solver/BiCgStab.cuh>
#include <Core/Algorithms/Solver/Cg.cuh>

namespace emberfield::iteration {
    /**
     * @struct emberfield::iteration::CgResources
     * @brief 持有矩阵快照和 CG 工作区。
     * @code{.cpp}
     * CgResources state(matrix);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct CgResources {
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
         * CgResources state(matrix);
         * @endcode
         */
        explicit CgResources(const CsrMatrix<T, I>& matrix) :
            context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
            z_(matrix.rowCount()), p_(matrix.rowCount()), product_(matrix.rowCount()) {}

        /** @brief 以算法规定的字段顺序借用当前工作向量。 @return 可写工作区视图。 */
        algorithms::CgWorkspace<T> workspace() { return {rhs_, x_, r_, z_, p_, product_}; }
    };
    /**
     * @struct emberfield::iteration::BiCgStabResources
     * @brief 保存矩阵上下文与固定工作向量。
     * @code{.cpp}
     * BiCgStabResources state(matrix);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct BiCgStabResources {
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
         * BiCgStabResources state(matrix);
         * @endcode
         */
        explicit BiCgStabResources(const CsrMatrix<T, I>& matrix) :
            context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
            shadow_(matrix.rowCount()), p_(matrix.rowCount()), v_(matrix.rowCount()), s_(matrix.rowCount()),
            t_(matrix.rowCount()), preconditionedP_(matrix.rowCount()), preconditionedS_(matrix.rowCount()) {}

        /** @brief 以算法规定的字段顺序借用当前工作向量。 @return 可写工作区视图。 */
        algorithms::BiCgStabWorkspace<T> workspace() {
            return {rhs_, x_, r_, shadow_, p_, v_, s_, t_, preconditionedP_, preconditionedS_};
        }
    };
} // namespace emberfield::iteration
