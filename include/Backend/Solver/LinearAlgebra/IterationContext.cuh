/**
 * @file include/Backend/Solver/LinearAlgebra/IterationContext.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理迭代算法借用的矩阵及向量执行资源。
 *
 * @details 上下文聚合规范 CSR、SpMV 计划和 BLAS 资源。反复调用时可重用执行资源与调用方提供的向量分配。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/SpmvPlan.cuh>
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/Operators/Vector/Iteration.cuh>
#include <memory>

namespace emberfield::linalg {
    /**
     * @class emberfield::linalg::IterationContext
     * @brief 持有与一份规范 CSR 绑定的迭代执行上下文。
     *
     * @details 可以从普通 CSR 创建独立的规范快照，或按值接收现有快照，与其他组件共享矩阵存储。
     * 两条构造路径均为本实例建立 SpMV 计划与 BLAS 资源。数据在矩阵所属设备上准备。
     * 构造完成后，普通 CSR 来源可释放。矩阵变更后需要新上下文。
     *
     * @par 借用与复用
     * operations() 返回轻量借用对象，算法可在同一上下文反复计算矩阵向量积、残差及向量更新。
     * 这些原语使用调用方提供的输出和工作向量。通常要求全局存储，非空向量与矩阵同设备。
     * copy() 直接使用向量传输接口，遵循其尺寸和设备约束。描述符和工作区可变，因此使用同一上下文须串行。
     *
     * @par 生命周期与失败边界
     * 上下文独占执行状态。借用对象须在上下文及其资源有效期间使用。
     * 构造异常会清理候选资源，计算异常可在写入一部分数据后传播。
     * 调用方应在提交运算前建立与外部流的依赖。
     *
     * @tparam T 系数及向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
     *
     * double measureResidual(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, const emberfield::Vector<double>& x,
     *     emberfield::Vector<double>& residual) {
     *     emberfield::linalg::IterationContext<double> context(matrix);
     *     auto operations = context.operations();
     *     operations.residual(rhs, x, residual);
     *     return operations.norm(residual);
     * }
     * @endcode
     */
    template <Scalar T, CsrIndex I = int>
    class IterationContext {
    public:
        /*!
         * @brief 从普通 CSR 准备独立规范快照和执行资源。
         * @details 校验库尺寸，在矩阵设备规范化 CSR 并验证系数有限性，然后创建 SpMV 和 BLAS 资源。
         * 准备失败时清理候选资源。
         * @param[in] matrix 来源矩阵，借用到构造返回。
         * @pre 外部矩阵写入已完成。
         * @throws std::length_error 行列数或输入规模超出相关运算范围。
         * @throws std::invalid_argument 无法规范化或结果出现非有限系数。
         * @note 设备、数学库及内存分配异常向调用方传播。
         */
        explicit IterationContext(const CsrMatrix<T, I>& matrix) {
            operators::detail::librarySize(matrix.rowCount());
            operators::detail::librarySize(matrix.columnCount());
            detail::OperationScope scope(matrix.rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(detail::freezeCanonical(matrix));
        }

        /*!
         * @brief 共享已有规范快照并建立独立执行资源。
         * @details 进入快照设备，为本上下文创建描述符、乘法暂存和 BLAS 资源。
         * @param[in] snapshot 按值接收的有效规范快照。
         * @throws std::length_error 行列数超出计算库尺寸范围。
         * @note 设备、数学库及内存分配异常向调用方传播。
         */
        explicit IterationContext(detail::CanonicalCsrSnapshot<T, I> snapshot) {
            operators::detail::librarySize(snapshot.matrix().rowCount());
            operators::detail::librarySize(snapshot.matrix().columnCount());
            detail::OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(std::move(snapshot));
        }

        /*!
         * @brief 释放迭代上下文所持的计划和库资源。
         */
        ~IterationContext() noexcept = default;
        IterationContext(const IterationContext&) = delete; //!< 禁止复制库资源。
        IterationContext& operator=(const IterationContext&) = delete; //!< 禁止复制库资源。

        /*!
         * @brief 借用绑定的规范矩阵。
         * @return 当前快照中的只读矩阵引用。
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return impl_->spmv_.matrix(); }

        /*!
         * @brief 借出矩阵与 BLAS 运算接口。
         * @return 借用当前计划和句柄的原语对象，其使用期受上下文约束。
         */
        operators::IterationOperations<T, I> operations() const noexcept {
            return operators::IterationOperations<T, I>(impl_->blas_.borrow(impl_->spmv_.view()));
        }

        /*!
         * @brief 使用已准备的稀疏计划计算 A*x。
         * @param[in] x 全局存储的输入向量，长度等于矩阵列数。
         * @param[out] y 全局存储的输出向量，长度等于矩阵行数。
         * @pre 非空向量属于计划设备，输入输出独立，外部冲突访问已完成。
         * @throws std::invalid_argument 形状、设备、存储或别名检查失败。
         * @note CUDA 或库异常向调用方传播。
         */
        void multiply(const Vector<T>& x, Vector<T>& y) { return operations().multiply(x, y); }

        /*!
         * @brief 计算并覆盖输出为 rhs - A*x。
         * @details 先写入矩阵乘积，再取负并累加右端。中途计算失败时，out 可能保存部分结果。
         * @param[in] rhs 原系统右端，长度等于行数。
         * @param[in] x 当前近似解，长度等于列数。
         * @param[out] out 已分配的残差向量，长度等于行数。
         * @pre 向量使用全局存储，非空向量在计划设备上。out 与两个输入独立，外部冲突访问已完成。
         * @throws std::invalid_argument 形状、设备、存储或别名检查失败。
         * @throws std::length_error 所需运算超出库计数范围。
         * @note CUDA 或库异常向调用方传播。
         */
        void residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
            return operations().residual(rhs, x, out);
        }

        /*!
         * @brief 同步清零已分配的全局存储向量。
         * @param[out] x 待清零的向量，非空时须属于计划设备。
         * @note 设备或清零错误向调用方传播。
         */
        void clear(Vector<T>& x) { return operations().clear(x); }

        /*!
         * @brief 将源向量复制到目标已有分配。
         * @details 直接使用向量传输接口，目标保留自身策略及地址。自复制由存储层处理。
         * @param[in] source 输入向量。
         * @param[out] target 等长目标，非空时须与源同设备。
         * @pre 外部冲突访问已完成。
         * @throws std::invalid_argument 两向量长度或设备不匹配。
         * @throws CudaError 传输失败。
         */
        void copy(const Vector<T>& source, Vector<T>& target) { target.copyDataFrom(source); }

        /*!
         * @brief 同步累加 y += alpha*x。
         * @param[in] alpha 缩放系数。
         * @param[in] x 源向量。
         * @param[in,out] y 等长累加目标。
         * @pre 向量满足底层全局存储、设备和别名要求。
         * @note 库、形状及执行异常向调用方传播。
         */
        void axpy(T alpha, const Vector<T>& x, Vector<T>& y) { return operations().axpy(alpha, x, y); }

        /*!
         * @brief 同步将 x 原位乘以 alpha。
         * @param[in] alpha 缩放系数。
         * @param[in,out] x 计划设备上的全局存储向量。
         * @note 底层执行异常向调用方传播。
         */
        void scale(T alpha, Vector<T>& x) { return operations().scale(alpha, x); }

        /*!
         * @brief 计算两个实数向量的内积。
         * @param[in] x 左向量。
         * @param[in] y 等长右向量。
         * @return 已同步的主机内积，空向量时为零。
         * @pre 非空向量使用计划设备上的全局存储。
         */
        T dot(const Vector<T>& x, const Vector<T>& y) { return operations().dot(x, y); }

        /*!
         * @brief 计算向量的二范数。
         * @param[in] x 全局存储向量，非空时属于计划设备。
         * @return 已同步的主机二范数，空向量时为零。
         */
        T norm(const Vector<T>& x) { return operations().norm(x); }

        /*!
         * @brief 用已有矩阵乘积执行一次带权 Jacobi 更新。
         * @details 将 weight 乘以 inverse 与 rhs - product 的逐点乘积，再累加至 x。
         * @param[in] weight 本轮校正权重。
         * @param[in] inverse 逆对角。
         * @param[in] rhs 原系统右端。
         * @param[in] product 与当前 x 对应的已有矩阵乘积。
         * @param[in,out] x 当前近似解及更新目标。
         * @pre 向量等长并使用计划设备上的全局存储。x 与只读输入独立。
         * @note CUDA 或输入检查异常向调用方传播。
         */
        void jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs, const Vector<T>& product, Vector<T>& x) {
            return operations().jacobi(weight, inverse, rhs, product, x);
        }

    private:
        /*!
         * @struct emberfield::linalg::IterationContext::Impl
         * @brief 持有 SpMV 计划与 BLAS 句柄的内部资源组。
         */
        struct Impl {
            /*!
             * @brief 用规范快照构造稀疏计划并建立 BLAS 资源。
             * @param[in] snapshot 按值传入的有效快照。
             * @pre 当前设备与快照设备一致。
             */
            explicit Impl(detail::CanonicalCsrSnapshot<T, I> snapshot) : spmv_(std::move(snapshot)) {}

            detail::SpmvPlan<T, I> spmv_; //!< 持有快照及描述符和工作区。
            execution::BlasHandle blas_{true}; //!< 迭代向量原语所用的 BLAS 资源。
        };

        std::unique_ptr<Impl> impl_; //!< 独占矩阵及执行资源。
    };
} // namespace emberfield::linalg
