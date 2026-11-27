/**
 * @file include/Core/Operators/Vector/Iteration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 不拥有资源的计算原语集合。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#pragma once
#include <Core/DataStructure/Execution/Views.cuh>
namespace emberfield::operators {
    /**
     * @class emberfield::operators::IterationOperations
     * @brief 借用执行计划的迭代计算接口，无分配和收敛控制。
     * @tparam T 实数。
     * @tparam I 索引。
     * @code
     * auto op=context.operations(); op.multiply(x,y);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IterationOperations {
    public:
        /*!
         * @brief 保存借用视图。
         * @param[in] execution 资源。
         * @pre 资源存活覆盖调用。
         * @note 无。
         * @code
         * IterationOperations<double> op(view);
         * @endcode
         */
        explicit IterationOperations(execution::IterationView<T, I> execution) : execution_(execution) {}
        /*!
         * @brief 计算 y=A*x。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 维度匹配，不别名，global 存储且同设备。
         * @note 无返回值。
         * @code
         * context.multiply(x, y);
         * @endcode
         */
        void multiply(const Vector<T>& x, Vector<T>& y);
        /*!
         * @brief 计算真实残差 out=rhs-A*x。
         * @param[in] rhs 右端项。
         * @param[in] x 当前解。
         * @param[out] out 输出。
         * @pre 维度匹配，同设备 global 向量，输出不与任一输入别名。
         * @note 无返回值。
         * @code
         * context.residual(rhs, x, out);
         * @endcode
         */
        void residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out);
        /*!
         * @brief 将工作向量清零。
         * @param[in,out] x 输入输出。
         * @pre 同设备 global 向量。
         * @note 无返回值。
         * @code
         * context.clear(x);
         * @endcode
         */
        void clear(Vector<T>& x);
        /*!
         * @brief 复制借用向量而不改变输出存储。
         * @param[in] source 输入。
         * @param[out] target 输出。
         * @pre 等长同设备global。
         * @note 无。
         * @code
         * context.copy(a,b);
         * @endcode
         */
        void copy(const Vector<T>& source, Vector<T>& target) {
            validate(source);
            validate(target);
            target.copyDataFrom(source);
        }

        /*!
         * @brief 执行 y+=alpha*x。

         * @param[in] alpha 系数。

         * @param[in] x 输入。

         * @param[out] y 输出。
         * @pre 等长 global 向量，同设备。

         * @note 无返回值。

         * @code
         * context.axpy(1, x, y);
         * @endcode
         */
        void axpy(T alpha, const Vector<T>& x, Vector<T>& y);
        /*!
         * @brief 执行 x*=alpha。
         * @param[in] alpha 系数。
         * @param[in,out] x 输入输出。
         * @pre global 向量，同设备。
         * @note 无返回值。
         * @code
         * context.scale(2, x);
         * @endcode
         */
        void scale(T alpha, Vector<T>& x);
        /*!
         * @brief 计算点积。
         * @param[in] x 输入。
         * @param[in] y 输入。
         * @pre 等长 global 向量，同设备。
         * @return 点积。
         * @code
         * auto d = context.dot(x, y);
         * @endcode
         */
        T dot(const Vector<T>& x, const Vector<T>& y);
        /*!
         * @brief 计算二范数。
         * @param[in] x 输入。
         * @pre global 向量，同设备。
         * @return 二范数。
         * @code
         * auto n = context.norm(x);
         * @endcode
         */
        T norm(const Vector<T>& x);
        /*!
         * @brief 执行 Jacobi 更新 x+=weight*inverse*(rhs-product)。
         * @param[in] weight 松弛系数。
         * @param[in] inverse 逆对角线。
         * @param[in] rhs 右端项。
         * @param[in] product 已计算的 A*x。
         * @param[in,out] x 输入输出。
         * @pre 等长 global 向量且同设备。
         * @note 无返回值。
         * @code
         * context.jacobi(0.7, inverse, rhs, product, x);
         * @endcode
         */
        void jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs, const Vector<T>& product, Vector<T>& x);


    private:
        /*!
         * @brief 检查工作向量。
         * @param[in] v 输入。
         * @pre 无。
         * @return 无，错误抛invalid_argument。
         * @code
         * validate(x);
         * @endcode
         */
        void validate(const Vector<T>& v) const {
            if (v.memoryType() != MemoryType::Global || (v.size() && v.deviceId() != execution_.sparse_.device_)) {
                throw std::invalid_argument("Iteration workspace requires same-device global vectors");
            }
        }
        execution::IterationView<T, I> execution_; //!< 仅借用句柄、矩阵及工作区。
    };
} // namespace emberfield::operators
