/**
 * @file include/Core/Algorithms/Solver/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行固定次数的加权 Jacobi 扫描。
 *
 * @details 调用方借出矩阵乘法计划、逆对角和乘积工作区，每次扫描先求
 * A*x，再统一应用校正。迭代次数固定，收敛判断由上层处理。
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
     *
     * @details 每轮通过既有 SpMV 计划求当前 A*x，然后在每个自由度上按 x
     * 加权更新，校正量为逆对角乘以尚未满足的右端。使用先前完整计算的乘积，因此同一轮各分量都基于该轮开始前的解。
     *
     * 零次扫描保留初值。每轮消耗一次稀疏矩阵向量乘和一次逐点更新，乘积空间由调用者预先分配。任何下层失败都可能留下部分更新的解或工作区。
     *
     * @param[in,out] operations 借用的矩阵乘法与逐点松弛执行对象。
     *
     * @tparam T 实数。
     * @tparam O 满足JacobiOperations的接口。
     * @param[in] sweeps 扫描次数。
     * @param[in] weight 松弛权重。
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
