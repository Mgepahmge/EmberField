/** @file LocalBlockExecution.cuh @brief 局部预条件子内部设备执行计划，不接受外部可写可信标志。 */
#pragma once
#include <Numerics/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <memory>

/** @brief 预条件模块共享的内部设备运算；所有实例仅允许串行调用。 */
namespace emberfield::preconditioner::detail {
    /// 每线程局部块的执行动作。
    enum class BlockAction { ForwardSor, BackwardSor, Ssor, Cholesky };

    /** @brief 保存块内CSR、因子和常驻工作区，供多个算法角色组合。
     * @tparam T 实数精度。@code LocalBlockExecution<double> plan(n,nnz,rp,ci,av,false,offsets,action,1.,1,budget);
     * @endcode */
    template <linalg::Scalar T>
    class LocalBlockExecution {
    public:
        /** @brief 校验并建立局部CSR及可选Cholesky因子。
         * @param rows 阶数。@param nonzeros 全矩阵非零数。@param offsets 规范CSR偏移。
         * @param columns 规范CSR列号。@param values 有限数值。@param wide 输入是否64位索引。
         * @param blocks 严格覆盖全部行的分界。@param action 固定动作。@param omega 松弛因子。
         * @param sweeps SOR扫描数。@param budget 候选持久及显式临时设备字节预算，包含来源快照估计。
         * @pre 当前设备正确，输入规范且只读，块大小1..128。@note 无返回值。
         * @code LocalBlockExecution<double> plan(n,nz,rp,ci,av,false,b,BlockAction::Ssor,1.,1,limit); @endcode */
        LocalBlockExecution(std::size_t rows, std::size_t nonzeros, const void* offsets, const void* columns,
                            const T* values, bool wide, std::span<const std::size_t> blocks, BlockAction action,
                            T omega, int sweeps, std::size_t budget);
        /** @brief RAII释放，无参数无额外约束。@note 无返回值。@code { LocalBlockExecution<double>
         * plan(n,nz,rp,ci,av,false,b,action,1.,1,budget); } @endcode */
        ~LocalBlockExecution();
        LocalBlockExecution(const LocalBlockExecution&) = delete; ///< 独占工作区，禁止复制。
        LocalBlockExecution& operator=(const LocalBlockExecution&) = delete; ///< 禁止复制赋值。
        /** @brief 从零计算局部动作，支持所有向量存储和别名。
         * @param rhs 有限输入。@param x 覆盖输出。@pre 维度设备匹配，无并发访问。
         * @note 无返回值；内部错误不提交输出，最终复制失败仅基本保证。
         * @code plan.apply(rhs,z); @endcode */
        void apply(const Vector<T>& rhs, Vector<T>& x);

    private:
        struct Impl; ///< 完整状态仅在实现单元定义。
        std::unique_ptr<Impl> impl_; ///< 独占设备数组、缓存及元数据。
    };

    /** @brief 在GPU提取正有限对角及其有限倒数，仅回传状态。
     * @tparam T 精度。@param n 阶数。@param rp 规范偏移。@param ci 规范列号。
     * @param av 数值。@param wide 是否宽索引。@param inverse 输出逆对角。@param status 单元素状态。
     * @pre 当前设备正确且地址有效。@note 无返回值，非法对角抛invalid_argument。
     * @code positiveDiagonal(n,rp,ci,av,false,d,status); @endcode */
    template <linalg::Scalar T>
    void positiveDiagonal(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inverse,
                          int* status);
    /** @brief 设备逐项缩放并检查输入/输出有限性。
     * @tparam T 精度。@param n 长度。@param inverse 逆对角。@param rhs 输入。@param result 输出。
     * @param status 复用状态。@pre 同设备有效数组。@note 无返回值，非有限抛runtime_error。
     * @code applyDiagonal(n,d,r,z,status); @endcode */
    template <linalg::Scalar T>
    void applyDiagonal(std::size_t n, const T* inverse, const T* rhs, T* result, int* status);
} // namespace emberfield::preconditioner::detail
