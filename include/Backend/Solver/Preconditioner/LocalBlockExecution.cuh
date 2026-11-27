/**
 * @file include/Backend/Solver/Preconditioner/LocalBlockExecution.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 局部预条件子内部设备执行计划，不接受外部可写可信标志。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */

/**
 * @namespace emberfield::preconditioner
 * @brief 提供可替换的预条件组件和局部块动作。
 */

#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <memory>

/**
 * @brief 预条件模块共享的内部设备运算；所有实例仅允许串行调用。
 */
namespace emberfield::preconditioner::detail {

    /**
     * @class emberfield::preconditioner::detail::LocalBlockExecution
     * @brief 保存块内CSR、因子和常驻工作区，供多个算法角色组合。
     * @tparam T 实数精度。

     * @code
     * LocalBlockExecution<double> plan(n,nnz,rp,ci,av,false,offsets,action,1.,1,budget);
     * @endcode
     */
    template <linalg::Scalar T>
    class LocalBlockExecution {
    public:
        /*!
         * @brief 校验并建立局部CSR及可选Cholesky因子。
         * @param[in] rows 阶数。
         * @param[in] nonzeros 全矩阵非零数。
         * @param[in] offsets 规范CSR偏移。
         * @param[in] columns 规范CSR列号。
         * @param[in] values 有限数值。
         * @param[in] wide 输入是否64位索引。
         * @param[in] blocks 严格覆盖全部行的分界。
         * @param[in] action 固定动作。
         * @param[in] omega 松弛因子。
         * @param[in] sweeps SOR扫描数。
         * @param[in] budget 候选持久及显式临时设备字节预算，包含来源快照估计。
         * @pre 当前设备正确，输入规范且只读，块大小1..128。
         * @note 无返回值。
         * @code
         * LocalBlockExecution<double> plan(n,nz,rp,ci,av,false,b,BlockAction::Ssor,1.,1,limit);
         * @endcode
         */
        LocalBlockExecution(std::size_t rows, std::size_t nonzeros, const void* offsets, const void* columns,
                            const T* values, bool wide, std::span<const std::size_t> blocks, BlockAction action,
                            T omega, int sweeps, std::size_t budget);
        /*!
         * @brief RAII释放，无参数无额外约束。
         * @note 无返回值。
         * @code
         * { LocalBlockExecution<double>
         * plan(n,nz,rp,ci,av,false,b,action,1.,1,budget); }
         * @endcode
         */
        ~LocalBlockExecution();
        LocalBlockExecution(const LocalBlockExecution&) = delete; //!< 独占工作区，禁止复制。
        LocalBlockExecution& operator=(const LocalBlockExecution&) = delete; //!< 禁止复制赋值。
        /*!
         * @brief 从零计算局部动作，支持所有向量存储和别名。
         * @param[in] rhs 有限输入。
         * @param[in] x 覆盖输出。
         * @pre 维度设备匹配，无并发访问。
         * @note 无返回值；内部错误不提交输出，最终复制失败仅基本保证。
         * @code
         * plan.apply(rhs,z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x);

    private:
        struct Impl; //!< 完整状态仅在实现单元定义。
        std::unique_ptr<Impl> impl_; //!< 独占设备数组、缓存及元数据。
    };

    /*!
     * @brief 在GPU提取正有限对角及其有限倒数，仅回传状态。
     * @tparam T 精度。

     * @param[in] n 阶数。

     * @param[in] rp 规范偏移。

     * @param[in] ci 规范列号。
     * @param[in] av 数值。

     * @param[in] wide 是否宽索引。

     * @param[out] inverse 输出逆对角。

     * @param[in] status 单元素状态。
     * @pre 当前设备正确且地址有效。

     * @note 无返回值，非法对角抛invalid_argument。
     * @code
     * positiveDiagonal(n,rp,ci,av,false,d,status);
     * @endcode
     */
    template <linalg::Scalar T>
    void positiveDiagonal(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inverse,
                          int* status);
    /*!
     * @brief 设备逐项缩放并检查输入/输出有限性。
     * @tparam T 精度。
     * @param[in] n 长度。
     * @param[in] inverse 逆对角。
     * @param[in] rhs 输入。
     * @param[out] result 输出。
     * @param[in] status 复用状态。
     * @pre 同设备有效数组。
     * @note 无返回值，非有限抛runtime_error。
     * @code
     * applyDiagonal(n,d,r,z,status);
     * @endcode
     */
    template <linalg::Scalar T>
    void applyDiagonal(std::size_t n, const T* inverse, const T* rhs, T* result, int* status);
} // namespace emberfield::preconditioner::detail
