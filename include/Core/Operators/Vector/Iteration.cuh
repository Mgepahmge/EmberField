/**
 * @file include/Core/Operators/Vector/Iteration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在借用的矩阵计划和 BLAS 资源上提供迭代原语。
 *
 * @details 运算对象提供乘法、残差、内积、范数、向量更新和逐点 Jacobi
 * 校正。各操作复用既有设备资源，算法层在这些原语之上决定迭代步与终止。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Execution/Views.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Dense.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>
namespace emberfield::operators {
    namespace detail {
        void launchJacobi(int n, float weight, const float* inverse, const float* rhs, const float* product, float* x,
                          cudaStream_t stream);
        void launchJacobi(int n, double weight, const double* inverse, const double* rhs, const double* product,
                          double* x, cudaStream_t stream);
    } // namespace detail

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
        void multiply(const Vector<T>& x, Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::multiply",
                                        emberfield::NvtxColor::Cyan);
            operators::multiply(execution_.sparse_, x, y);
        }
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
        void residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::residual",
                                        emberfield::NvtxColor::Cyan);
            validate(rhs);
            if (rhs.size() != out.size() || (rhs.size() && rhs.data() == out.data())) {
                throw std::invalid_argument("Residual shape or alias mismatch");
            }
            multiply(x, out);
            scale(T(-1), out);
            axpy(T(1), rhs, out);
        }
        /*!
         * @brief 将工作向量清零。
         * @param[in,out] x 输入输出。
         * @pre 同设备 global 向量。
         * @note 无返回值。
         * @code
         * context.clear(x);
         * @endcode
         */
        void clear(Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::clear",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            detail::OperationScope scope(execution_.sparse_.device_);
            detail::zero(x.deviceData(), x.size());
        }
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
         *
         * @param[in] alpha 系数。
         *
         * @param[in] x 输入。
         *
         * @param[out] y 输出。
         * @pre 等长 global 向量，同设备。
         *
         * @note 无返回值。
         *
         * @code
         * context.axpy(1, x, y);
         * @endcode
         */
        void axpy(T alpha, const Vector<T>& x, Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::axpy",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            validate(y);
            if (x.size() != y.size()) {
                throw std::invalid_argument("AXPY shape mismatch");
            }
            if (x.empty()) {
                return;
            }
            detail::OperationScope scope(execution_.sparse_.device_);
            dense::blasAxpy(execution_.blas_, detail::librarySize(x.size()), alpha, x.deviceData(), y.deviceData(),
                            execution_.sparse_.stream_);
        }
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
        void scale(T alpha, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::scale",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            if (x.empty()) {
                return;
            }
            detail::OperationScope scope(execution_.sparse_.device_);
            dense::blasScale(execution_.blas_, detail::librarySize(x.size()), alpha, x.deviceData(),
                             execution_.sparse_.stream_);
        }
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
        T dot(const Vector<T>& x, const Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::dot",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            validate(y);
            if (x.size() != y.size()) {
                throw std::invalid_argument("Dot shape mismatch");
            }
            T result{};
            if (x.empty()) {
                return result;
            }
            detail::OperationScope scope(execution_.sparse_.device_);
            if constexpr (std::same_as<T, float>) {
                execution::check(cublasSdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1,
                                            y.deviceData(), 1, &result),
                                 "cuBLAS iteration reduction");
            }
            else {
                execution::check(cublasDdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1,
                                            y.deviceData(), 1, &result),
                                 "cuBLAS iteration reduction");
            }
            return result;
        }
        /*!
         * @brief 计算二范数。
         * @param[in] x 输入。
         * @pre global 向量，同设备。
         * @return 二范数。
         * @code
         * auto n = context.norm(x);
         * @endcode
         */
        T norm(const Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::norm",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            T result{};
            if (x.empty()) {
                return result;
            }
            detail::OperationScope scope(execution_.sparse_.device_);
            if constexpr (std::same_as<T, float>) {
                execution::check(
                    cublasSnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result),
                    "cuBLAS iteration reduction");
            }
            else {
                execution::check(
                    cublasDnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result),
                    "cuBLAS iteration reduction");
            }
            return result;
        }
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
        void jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs, const Vector<T>& product, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::jacobi",
                                        emberfield::NvtxColor::Cyan);
            validate(inverse);
            validate(rhs);
            validate(product);
            validate(x);
            if (inverse.size() != x.size() || rhs.size() != x.size() || product.size() != x.size()) {
                throw std::invalid_argument("Jacobi shape mismatch");
            }
            if (x.empty()) {
                return;
            }
            detail::OperationScope scope(execution_.sparse_.device_);
            const int n = detail::librarySize(x.size());
            detail::launchJacobi(n, weight, inverse.deviceData(), rhs.deviceData(), product.deviceData(),
                                 x.deviceData(), execution_.sparse_.stream_);
        }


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
