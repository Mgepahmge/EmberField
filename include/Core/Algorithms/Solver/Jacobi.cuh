/**
 * @file include/Core/Algorithms/Solver/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用存储执行固定次数加权Jacobi扫描。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
namespace emberfield::algorithms {
    /**
     * @brief 具有SpMV和逐点松弛动作的借用运算接口。
     */
    template <class O, class T>
    concept JacobiOperations = linalg::Scalar<T> && requires(O& op, const Vector<T>& in, Vector<T>& out, T weight) {
        { op.multiply(in, out) } -> std::same_as<void>;
        { op.jacobi(weight, in, in, in, out) } -> std::same_as<void>;
    };
    /*!
     * @brief 保留初值并执行固定次数扫描。
     * @tparam T 实数。
     * @tparam O 满足JacobiOperations的接口。
     * @param[in] sweeps 扫描次数。
     * @param[in] weight 松弛权重。
     * @param[in] operations 借用执行资源。
     * @param[in] inverse 逆对角线。
     * @param[in] rhs 右端项。
     * @param[in,out] x 原地解。
     * @param[in,out] product 可写矩阵乘积工作区。
     * @pre 配置有效，同设备等长global数组，输出与只读输入不交叠；资源覆盖调用。
     * @note 无；执行失败允许工作区部分修改，不分配存储。
     * @code
     * jacobi(2,0.7,op,inverse,rhs,x,product);
     * @endcode
     */
    template <linalg::Scalar T, class O>
        requires JacobiOperations<O, T>
    void jacobi(int sweeps, T weight, O& operations, const Vector<T>& inverse, const Vector<T>& rhs, Vector<T>& x,
                Vector<T>& product) {
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            EMBERFIELD_NVTX_SCOPE("emberfield::Jacobi::sweep");
            operations.multiply(x, product);
            operations.jacobi(weight, inverse, rhs, product, x);
        }
    }
} // namespace emberfield::algorithms
