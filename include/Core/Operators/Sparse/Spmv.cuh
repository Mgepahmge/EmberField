/**
 * @file include/Core/Operators/Sparse/Spmv.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用计划资源的同步SpMV原语。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#pragma once
#include <Core/DataStructure/Execution/Views.cuh>
namespace emberfield::operators {
    /*!
     * @brief 同步写y=A*x，不分配描述符或临时空间。
     * @tparam T 实数。
     * @tparam I 索引。
     * @param[in] resource 已准备资源。
     * @param[in] x 只读输入。
     * @param[in] y 覆盖输出。
     * @pre x长为矩阵列数，y长为行数，同设备global且无重叠。
     * @note 无；库异常传播，失败后不得使用本次输出。
     * @code
     * multiply(plan.view(),x,y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    void multiply(execution::SparseView<T, I> resource, const Vector<T>& x, Vector<T>& y);
    /*!
     * @brief 查询SpMV工作空间，不分配内存。
     * @tparam T 实数。
     * @tparam I 索引。
     * @param[in] resource 描述符已绑定合法占位数据。
     * @pre 所属设备正确。
     * @return 所需字节，空模式为零。
     * @code
     * auto bytes=spmvWorkspaceSize(resource);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    std::size_t spmvWorkspaceSize(execution::SparseView<T, I> resource);
} // namespace emberfield::operators
