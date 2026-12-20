/**
 * @file include/Core/Algorithms/Solver/KrylovContracts.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 声明 Krylov 算法所需的编译期操作契约。
 *
 * @details
 * 概念描述可借用运算、固定预条件动作及观察回调的调用方式。数学性质、同设备条件和缓冲区别名边界仍由调用方与具体执行接口保证。
 */
#pragma once
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <concepts>

/**
 * @namespace emberfield::algorithms
 * @brief 定义领域算法使用的编译期接口。
 */
namespace emberfield::algorithms {
    /**
     * @brief 定义 CG 与 BiCGStab 等迭代算法借用的计算原语接口。
     *
     * @details
     * copy 复制输入，multiply 计算绑定矩阵的乘积，residual 计算 b-Ax，axpy 计算 y←y+αx，scale 原位缩放向量。dot 与 norm
     * 分别返回内积和欧氏范数，结果以 T 表示，供主机端迭代公式和终止判断使用。
     *
     * 概念仅在编译期约束表达式及返回类型。运算对象须绑定一致的矩阵及执行资源，调用者负责保证向量维度、设备、别名及执行顺序符合实际算子的契约。
     *
     * @tparam O 借用的运算对象类型。
     * @tparam T 实数标量类型。
     */
    template <class O, class T>
    concept KrylovOperations =
        linalg::Scalar<T> && requires(O& op, const Vector<T>& input, Vector<T>& output, T alpha) {
            { op.copy(input, output) } -> std::same_as<void>;
            { op.multiply(input, output) } -> std::same_as<void>;
            { op.residual(input, input, output) } -> std::same_as<void>;
            { op.axpy(alpha, input, output) } -> std::same_as<void>;
            { op.scale(alpha, output) } -> std::same_as<void>;
            { op.dot(input, input) } -> std::same_as<T>;
            { op.norm(input) } -> std::same_as<T>;
        };
    /**
     * @brief 定义迭代算法所需的预条件应用接口。
     *
     * @details
     * apply
     * 接收只读右端并写入预条件结果，允许执行对象复用内部工作区。预条件动作应在迭代前准备完成，并满足具体求解算法要求的数学性质，例如
     * PCG 所需的对称正定性。编译期约束只检查调用形式与返回类型。
     *
     * @tparam P 预条件动作类型。
     * @tparam T 实数标量类型。
     */
    template <class P, class T>
    concept PreconditionAction = linalg::Scalar<T> && requires(P& p, const Vector<T>& rhs, Vector<T>& x) {
        { p.apply(rhs, x) } -> std::same_as<void>;
    };
    /**
     * @brief 约束接收迭代状态的无异常观察回调。
     *
     * @details
     * 回调通过常量引用读取 IterationInfo<T>，可用于进度呈现或记录迭代统计。调用表达式必须满足 noexcept 并返回
     * void。若需要跨调用保留状态，应复制快照中的数据。
     *
     * @tparam O 观察者类型。
     * @tparam T 实数标量类型。
     */
    template <class O, class T>
    concept IterationSink = linalg::Scalar<T> && requires(O& observer, const IterationInfo<T>& info) {
        { observer(info) } noexcept -> std::same_as<void>;
    };
} // namespace emberfield::algorithms
