/**
 * @file include/Core/Operators/Sparse/System.cuh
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
namespace emberfield::operators::system {

    /*!
     * @brief 写入互不重复的规定温度。

     * @param[in] count 数量。

     * @param[in] ids 编号。

     * @param[in] g 值。
     * @param[out] x 目标。

     * @pre 数组合法且无重复。

     * @note 写副本，无返回。
     * @code
     * project(...);
     * @endcode
     */
    void project(std::size_t count, const std::uint64_t* ids, const double* g, double* x);

    /*!
     * @brief 检查温度场物理范围与规定值。

     * @param[in] n 维度。

     * @param[in] x 场。

     * @param[in] count 约束数。
     * @param[in] dofs 约束。

     * @param[in] values 规定值。

     * @param[in] flag 状态。

     * @pre 数组有效。
     * @note 写状态，无返回。

     * @code
     * temperature(...);
     * @endcode
     */
    void temperature(std::size_t n, const double* x, std::size_t count, const std::uint64_t* dofs, const double* values,
                     int* flag);

    /*!
     * @brief 检查行内严格列序、对角与有限数值。

     * @param[in] n 行数。

     * @param[in] rp 偏移。
     * @param[in] ci 列。

     * @param[in] v 值。

     * @param[in] flag 错误状态。

     * @pre CSR基础结构有效。
     * @note 写状态，无返回。

     * @code
     * canonical(...);
     * @endcode
     */
    void canonical(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* v, int* flag);

    /*!
     * @brief 校验向量数值。

     * @param[in] n 数量。

     * @param[in] x 向量。

     * @param[in] flag 状态。
     * @pre 数组有效。

     * @note 写状态，无返回。

     * @code
     * finiteVector(...);
     * @endcode
     */
    void finiteVector(std::size_t n, const double* x, int* flag);

    /*!
     * @brief 比较同长结构数组。

     * @param[in] n 长度。

     * @param[in] a 左数组。

     * @param[in] b 右数组。
     * @param[in] flag 状态。

     * @pre 同设备。

     * @note 写状态，无返回。

     * @code
     * equalPattern(...);
     * @endcode
     */
    void equalPattern(std::size_t n, const std::int64_t* a, const std::int64_t* b, int* flag);

    /*!
     * @brief 逐项组合空间与质量系数。

     * @param[in] n 非零数。

     * @param[in] spatial S。
     * @param[in,out] mass 输入输出M/dt。

     * @param[in] dt 步长。

     * @param[out] out A。

     * @param[in] flag 状态。
     * @pre 输入有限。

     * @note 写候选，无返回。

     * @code
     * combine(...);
     * @endcode
     */
    void combine(std::size_t n, const double* spatial, double* mass, double dt, double* out, int* flag);

    /*!
     * @brief 相加历史项和外载荷。

     * @param[in] n 维度。

     * @param[in] load 外载荷。

     * @param[in] rhs 输入历史项及输出。
     * @param[in] flag 状态。

     * @pre 同形。

     * @note 写候选，无返回。

     * @code
     * addLoad(...);
     * @endcode
     */
    void addLoad(std::size_t n, const double* load, double* rhs, int* flag);

    /*!
     * @brief 用原矩阵同时执行规定值消元。

     * @param[in] n 维度。

     * @param[in] rp 偏移。

     * @param[in] ci 列。
     * @param[in] old 原矩阵。

     * @param[in] oldRhs 原右端。

     * @param[in] mask 已知掩码。

     * @param[in] g 已知值。
     * @param[out] out 新矩阵。

     * @param[in] rhs 新右端。

     * @param[in] flag 状态。

     * @pre 规范图含全对角。
     * @note 写候选，无返回。

     * @code
     * eliminate(...);
     * @endcode
     */
    void eliminate(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* old,
                   const double* oldRhs, const unsigned char* mask, const double* g, double* out, double* rhs,
                   int* flag);

} // namespace emberfield::operators::system
