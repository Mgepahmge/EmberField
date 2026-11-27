/**
 * @file include/Core/Operators/Sparse/LocalBlock.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用设备数组的启动接口，不分配资源。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::operators::local {
    using preconditioner::detail::BlockAction;
    /*!
     * @brief 提取对角，可选择正值约束。
     * @tparam T 标量。
     * @param[in] n 行数。
     * @param[in] rp 偏移。
     * @param[in] ci 列号。
     * @param[in] av 数值。
     * @param[in] wide 宽索引。
     * @param[in] inv 逆对角输出。
     * @param[in] positive 是否要求正。
     * @param[in] status 状态。
     * @pre 规范有限CSR。
     * @note 无返回值。
     * @code
     * diagonalKernel(n,rp,ci,av,false,d,true,status);
     * @endcode
     */
    template <linalg::Scalar T>
    void diagonalKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inv, bool positive,
                        int* status);

    /*!
     * @brief 并行对角缩放。

     * @tparam T 标量。

     * @param[in] n 长度。

     * @param[in] inv 逆对角。
     * @param[in] rhs 输入。

     * @param[out] out 输出。

     * @param[in] status 状态。

     * @pre 地址合法。

     * @note 无返回值。
     * @code
     * scaleKernel(n,d,r,z,s);
     * @endcode
     */
    template <linalg::Scalar T>
    void scaleKernel(std::size_t n, const T* inv, const T* rhs, T* out, int* status);

    /*!
     * @brief 验证完整矩阵数值对称性，缺失转置项按零处理。

     * @tparam T 标量。
     * @param[in] n 行数。

     * @param[in] rp 偏移。

     * @param[in] ci 列号。

     * @param[in] av 数值。

     * @param[in] wide 宽索引。
     * @param[in] status 状态。

     * @pre 规范有限方阵。

     * @note 无返回值。
     * @code
     * symmetryKernel(n,rp,ci,av,false,s);
     * @endcode
     */
    template <linalg::Scalar T>
    void symmetryKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, int* status);

    /*!
     * @brief 每线程一块计数局部非零。

     * @param[in] q 块数。

     * @param[in] blocks 分界。

     * @param[in] rp 原偏移。
     * @param[in] ci 列号。

     * @param[in] wide 索引宽度。

     * @param[in] counts 行计数，首项为零。
     * @pre 地址有效。

     * @note 无返回值。

     * @code
     * countKernel(q,b,rp,ci,w,c);
     * @endcode
     */
    void countKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, bool wide,
                     std::size_t* counts);

    /*!
     * @brief 按规范原行序填充局部CSR。

     * @tparam T 标量。

     * @param[in] q 块数。

     * @param[in] blocks 分界。
     * @param[in] rp 原偏移。

     * @param[in] ci 原列号。

     * @param[in] av 原数值。

     * @param[in] wide 索引宽度。
     * @param[in] localRp 局部偏移。

     * @param[in] localCi 块内列号输出。

     * @param[in] localAv 数值输出。
     * @pre 已计数并扫描。

     * @note 无返回值。

     * @code
     * fillKernel(q,b,rp,ci,av,w,p,c,v);
     * @endcode
     */
    template <linalg::Scalar T>
    void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const T* av, bool wide,
                    const std::size_t* localRp, std::size_t* localCi, T* localAv);

    /*!
     * @brief 分解每个局部SPD块，下三角因子行主序保存。

     * @tparam T 标量。
     * @param[in] q 块数。

     * @param[in] blocks 分界。

     * @param[in] fp 稠密块偏移。

     * @param[in] rp 局部偏移。
     * @param[in] ci 局部列号。

     * @param[in] av 局部数值。

     * @param[in] factor 因子输出。

     * @param[in] status 状态。
     * @pre 数值对称正对角，未必正定。

     * @note 无返回值。

     * @code
     * factorKernel(q,b,fp,rp,ci,av,f,s);
     * @endcode
     */
    template <linalg::Scalar T>
    void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                      const std::size_t* ci, const T* av, T* factor, int* status);

    /*!
     * @brief 每线程块内固定顺序求解，不读取邻块解。

     * @tparam T 标量。
     * @param[in] q 块数。

     * @param[in] blocks 分界。

     * @param[in] rp 局部偏移。

     * @param[in] ci 局部列号。
     * @param[in] av 局部数值。

     * @param[in] inv 逆对角。

     * @param[in] fp 因子偏移，可空。

     * @param[in] factor 因子，可空。
     * @param[in] action 动作。

     * @param[in] omega 因子。

     * @param[in] sweeps 固定扫描数。

     * @param[in] rhs 输入。
     * @param[out] z 输出。

     * @param[in] aux 辅助向量。

     * @param[in] status 状态。

     * @pre 状态成功建立。
     * @note 无返回值。

     * @code
     * solveKernel(q,b,rp,ci,av,d,fp,f,a,w,s,r,z,y,e);
     * @endcode
     */
    template <linalg::Scalar T>
    void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                     const T* av, const T* inv, const std::size_t* fp, const T* factor, BlockAction action, T omega,
                     int sweeps, const T* rhs, T* z, T* aux, int* status);

} // namespace emberfield::operators::local
