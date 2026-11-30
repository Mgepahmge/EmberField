/**
 * @file include/Backend/Solver/LinearAlgebra/IterationContext.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理迭代求解的 CSR 快照、SpMV 计划和 cuBLAS 资源。
 *
 * @details 上下文可接收通用 CSR 或已有规范快照，在矩阵设备上建好可复用乘法计划与 BLAS 句柄。operations 提供不含所有权的
 * Core 运算对象， 供求解递推借用。
 *
 * 同一实例上的运算应串行，销毁上下文会结束借用。多次迭代可在原矩阵不变的前提下复用执行资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/SpmvPlan.cuh>
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/Operators/Vector/Iteration.cuh>
#include <memory>

namespace emberfield::linalg {
    /**
     * @class emberfield::linalg::IterationContext
     * @brief 持有规范化矩阵快照，复用 cuBLAS/cuSPARSE 资源；不可复制。
     * @tparam T 浮点类型。
     * @tparam I CSR 索引。
     * @details 输入工作向量必须为相同设备上的 global 向量。方法为同步操作。
     * @par 资源与复用
     * 构造时规范化并深拷贝矩阵，分配 cuBLAS/cuSPARSE 句柄、SpMV 描述符、占位向量和工作区。
     * 后续 multiply 仅重新绑定输入输出地址，不重新分配描述符或工作区。
     * 本类通过组合拥有这些资源，不继承矩阵；调用者可在构造完成后销毁原矩阵。
     * @par 契约与同步
     * 这是面向迭代缓存的低层接口，主动要求 global 向量；高层组件负责其他策略的暂存。
     * 默认流执行并同步返回，自动选择所属设备并恢复调用方设备。描述符绑定可变，
     * 因而同一实例不可并发调用。multiply/residual 输出不允许与输入别名。
     * @par 适用范围
     * 支持矩形 SpMV，向量长度受 cuBLAS 的 int 接口限制。零非零数矩阵走清零路径。
     * 不包含收敛判断、平滑次数或多层递归，所有算法控制属于调用组件。
     *
     * @par 使用示例
     * @code{.cpp}
     * // x、y 是矩阵所在设备上的全局向量，长度分别等于列数和行数。
     * IterationContext<double> context(matrix);
     * context.multiply(x, y);
     * const auto norm = context.norm(y);
     * @endcode
     */
    template <Scalar T, CsrIndex I = int>
    class IterationContext {
    public:
        /*!
         * @brief 建立矩阵快照及库资源。
         *
         * @details 检查行列的库尺寸，在源矩阵所属设备上冻结一份规范快照。以新快照初始化 SpMV 计划、BLAS
         * 句柄及所需描述符和工作区，供后续迭代复用。
         *
         * 构造完成后可释放原矩阵，快照由上下文独立持有。源系数若发生变化，应创建新的上下文；已有视图不能被用来重新绑定矩阵。
         *
         * @throws std::length_error 行数或列数超出计算库接口范围。
         *
         * @param[in] matrix 有限值 CSR。
         * @pre CUDA 设备可用，维度不超过 INT_MAX。
         * @note 无返回值。
         * @code{.cpp}
         * IterationContext<double> context(matrix);
         * @endcode
         */
        explicit IterationContext(const CsrMatrix<T, I>& matrix) {
            operators::detail::librarySize(matrix.rowCount());
            operators::detail::librarySize(matrix.columnCount());
            detail::OperationScope scope(matrix.rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(detail::freezeCanonical(matrix));
        }
        /*!
         * @brief 共享独立规范快照，不重复导入或复制矩阵。
         *
         * @details
         * 从已有快照读出矩阵维度和设备，在同设备建立本实例的执行对象。矩阵数据通过共享快照保留，避免为多次设备乘法准备重复的规范副本。
         *
         * 本实例独立持有可重绑的描述符及工作区。两个上下文可借用同一快照，各自的执行状态仍受自身生命周期与串行使用契约约束。
         *
         * @throws std::length_error 行数或列数超出计算库接口范围。
         *
         * @param[in] snapshot 已发布快照。
         * @pre 维度不超过INT_MAX，CUDA设备有效。
         * @note 无。
         * @code{.cpp}
         * IterationContext<double> context(frozen);
         * @endcode
         */
        explicit IterationContext(detail::CanonicalCsrSnapshot<T, I> snapshot) {
            operators::detail::librarySize(snapshot.matrix().rowCount());
            operators::detail::librarySize(snapshot.matrix().columnCount());
            detail::OperationScope scope(snapshot.matrix().rowOffsets().deviceId());
            impl_ = std::make_unique<Impl>(std::move(snapshot));
        }
        /*!
         * @brief 释放所属设备上的资源，无参数、无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * {
         *     IterationContext<double> context(matrix);
         * }
         * @endcode
         */
        ~IterationContext() noexcept = default;
        IterationContext(const IterationContext&) = delete; //!< 禁止复制库资源。
        IterationContext& operator=(const IterationContext&) = delete; //!< 禁止复制库资源。
        /*!
         * @brief 获取矩阵快照，无参数、无额外约束。
         * @return 只读矩阵。
         * @code{.cpp}
         * auto n = context.matrix().rowCount();
         * @endcode
         */
        const CsrMatrix<T, I>& matrix() const noexcept { return impl_->spmv_.matrix(); }
        /*!
         * @brief 获取无所有权的原语接口。无参数。
         * @pre 上下文存活，不并发调用。
         * @return 借用资源值。
         * @code{.cpp}
         * auto op = context.operations();
         * @endcode
         */
        operators::IterationOperations<T, I> operations() const noexcept {
            return operators::IterationOperations<T, I>(impl_->blas_.borrow(impl_->spmv_.view()));
        }
        /*!
         * @brief 利用既有 SpMV 计划同步计算矩阵向量积。
         *
         * @details
         * 计算原语检查向量形状、全局设备存储和读写别名，按当前 x、y 重绑描述符后执行
         * A*x。上下文已经分配描述符与工作区，复用不依赖 x 与 y 保持上次地址。
         *
         * 输出在返回时可用于下一步原语，矩阵模式为空时走清零路径。换用不同系数需要新的快照和执行计划。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 维度匹配，不别名，global 存储且同设备。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * context.multiply(x, y);
         * @endcode
         */
        void multiply(const Vector<T>& x, Vector<T>& y) { return operations().multiply(x, y); }
        /*!
         * @brief 基于快照计算真实残差并覆盖输出。
         *
         * @details
         * 先计算 out=A*x，再把 out 取负并累加当前 RHS，得到 rhs-A*x。真实残差可用于求解终止验证或与递推残差对照。
         *
         * 右端项在全部步骤完成前都需要有效，out 不可与 rhs 或 x 别名。操作同步返回并重用已准备的矩阵和 BLAS 资源。
         * @param[in] rhs 右端项。
         * @param[in] x 当前解。
         * @param[out] out 输出。
         * @pre 维度匹配，同设备 global 向量，输出不与任一输入别名。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * context.residual(rhs, x, out);
         * @endcode
         */
        void residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
            return operations().residual(rhs, x, out);
        }
        /*!
         * @brief 将工作向量清零。
         * @param[in,out] x 输入输出。
         * @pre 同设备 global 向量。
         * @note 无返回值。
         * @code{.cpp}
         * context.clear(x);
         * @endcode
         */
        void clear(Vector<T>& x) { return operations().clear(x); }
        /*!
         * @brief 复制借用向量而不改变输出存储。
         * @param[in] source 输入。
         * @param[out] target 输出。
         * @pre 等长同设备global。
         * @note 无。
         * @code{.cpp}
         * context.copy(a, b);
         * @endcode
         */
        void copy(const Vector<T>& source, Vector<T>& target) { target.copyDataFrom(source); }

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
         * @code{.cpp}
         * context.axpy(1, x, y);
         * @endcode
         */
        void axpy(T alpha, const Vector<T>& x, Vector<T>& y) { return operations().axpy(alpha, x, y); }
        /*!
         * @brief 执行 x*=alpha。
         * @param[in] alpha 系数。
         * @param[in,out] x 输入输出。
         * @pre global 向量，同设备。
         * @note 无返回值。
         * @code{.cpp}
         * context.scale(2, x);
         * @endcode
         */
        void scale(T alpha, Vector<T>& x) { return operations().scale(alpha, x); }
        /*!
         * @brief 计算点积。
         * @param[in] x 输入。
         * @param[in] y 输入。
         * @pre 等长 global 向量，同设备。
         * @return 点积。
         * @code{.cpp}
         * auto d = context.dot(x, y);
         * @endcode
         */
        T dot(const Vector<T>& x, const Vector<T>& y) { return operations().dot(x, y); }
        /*!
         * @brief 计算二范数。
         * @param[in] x 输入。
         * @pre global 向量，同设备。
         * @return 二范数。
         * @code{.cpp}
         * auto n = context.norm(x);
         * @endcode
         */
        T norm(const Vector<T>& x) { return operations().norm(x); }
        /*!
         * @brief 用已计算的乘积执行一次逐点 Jacobi 校正。
         *
         * @details
         * 每个自由度读取旧乘积、右端项、逆对角及当前解，用权重乘局部残差后原位更新 x。本函数接受上层预先计算的 A*x，
         * 因此不会在更新过程中再次读取正在改写的近似解计算邻接项。
         *
         * 调用方按完整扫描顺序先执行乘法。权重及逆对角的数学适用性由算法与准备阶段保证。
         * @param[in] weight 松弛系数。
         * @param[in] inverse 逆对角线。
         * @param[in] rhs 右端项。
         * @param[in] product 已计算的 A*x。
         * @param[in,out] x 输入输出。
         * @pre 等长 global 向量且同设备。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * context.jacobi(0.7, inverse, rhs, product, x);
         * @endcode
         */
        void jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs, const Vector<T>& product, Vector<T>& x) {
            return operations().jacobi(weight, inverse, rhs, product, x);
        }

    private:
        struct Impl {
            explicit Impl(detail::CanonicalCsrSnapshot<T, I> snapshot) : spmv_(std::move(snapshot)) {}

            detail::SpmvPlan<T, I> spmv_;
            execution::BlasHandle blas_{true};
        };
        std::unique_ptr<Impl> impl_; //!< 独占矩阵及执行资源。
    };
} // namespace emberfield::linalg
