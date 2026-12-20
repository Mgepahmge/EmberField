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
     * @brief 约束加权 Jacobi 所需的矩阵乘法和逐点更新接口。
     *
     * @details
     * multiply 将输入向量的矩阵乘积写入独立工作区。jacobi
     * 以权重、逆对角、右端及乘积作为输入，对当前解执行逐点校正。两个操作均返回
     * void，并允许执行对象更新其内部资源状态。调用者负责保证两者使用一致的矩阵、设备与向量长度。
     *
     * @tparam O 借用的运算对象类型。
     * @tparam T 满足 linalg::Scalar 的标量类型。
     */
    template <class O, class T>
    concept JacobiOperations = linalg::Scalar<T> && requires(O& op, const Vector<T>& in, Vector<T>& out, T weight) {
        { op.multiply(in, out) } -> std::same_as<void>;
        { op.jacobi(weight, in, in, in, out) } -> std::same_as<void>;
    };

    /*!
     * @brief 对已有近似解执行固定次数的加权 Jacobi 平滑。
     *
     * @details
     * 每轮先调用 multiply 将当前近似解的矩阵乘积 Ax 写入 product，然后调用逐点更新原语，按照
     * x_i←x_i+ω(A_ii)⁻¹(b_i-product_i)
     * 修正每个自由度。完整乘积在更新解之前计算，因此该轮所有分量均以同一个旧解为依据，即使最终写入发生在原向量中也保持
     * Jacobi 的迭代语义。
     *
     * 调用方负责准备矩阵乘法计划、逆对角及工作区，并选择与矩阵性质相适应的松弛权重。入口保留给定初值，固定次数的平滑适用于多重网格前后平滑与其他需要确定工作量的计算流程。扫描次数非正时保留原解。每轮执行一次
     * SpMV 和一次线性复杂度的逐点更新，整个过程复用等长乘积向量。
     *
     * 算法不执行残差范数规约或收敛判断。借用操作失败时，解和工作区可能已被部分更新。
     *
     * @tparam T 实数标量类型。
     * @tparam O 满足 JacobiOperations 的运算对象类型。
     * @param[in] sweeps 平滑扫描次数。
     * @param[in] weight 松弛权重 ω。
     * @param[in,out] operations 已绑定完整矩阵的乘法及更新执行对象。
     * @param[in] inverse 对应矩阵各行的有效逆对角。
     * @param[in] rhs 只读右端项。
     * @param[in,out] x 初始近似解及全部扫描结束后的解。
     * @param[out] product 最后一轮更新之前的矩阵乘积，零轮时不写入。
     * @pre 各向量等长、位于同一设备且满足借用操作的存储与别名契约。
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
