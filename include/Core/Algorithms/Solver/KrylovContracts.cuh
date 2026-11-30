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
 * @brief 领域算法接口约束，不依赖Backend实现。 */
namespace emberfield::algorithms {
    /**
     * @brief 规定迭代所需的原位运算，尺寸、设备及别名为运行期前提。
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
     * @brief 已准备的固定线性预条件动作，不认证数学性质。
     */
    template <class P, class T>
    concept PreconditionAction = linalg::Scalar<T> && requires(P& p, const Vector<T>& rhs, Vector<T>& x) {
        { p.apply(rhs, x) } -> std::same_as<void>;
    };
    /**
     * @brief 接收临时标量快照的无异常回调。
     */
    template <class O, class T>
    concept IterationSink = linalg::Scalar<T> && requires(O& observer, const IterationInfo<T>& info) {
        { observer(info) } noexcept -> std::same_as<void>;
    };
} // namespace emberfield::algorithms
