/**
 * @file include/Core/Operators/Sparse/Checks.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动 CSR 列序与数值有限性检查。
 *
 * @details 分派按索引宽度或浮点精度决定，设备端仅更新错误标志。调用方负责提供已校验形状、清空状态及同步检查。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace emberfield::operators::checks {

    /*!
     * @brief 一线程检查一行严格列序。
     *
     * @tparam I CSR索引。
     * @param[in] n 行数。
     *
     * @param[in] rp 偏移。
     *
     * @param[in] ci 列。
     *
     * @param[in] bad 状态。
     * @pre 基础CSR合法。
     *
     * @note 无。
     *
     * @code
     * ordered(n,rp,ci,bad);
     * @endcode
     */
    void ordered(std::size_t n, const std::int32_t* rp, const std::int32_t* ci, int* bad);
    void ordered(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, int* bad);

    /*!
     * @brief 检查有限值。
     *
     * @tparam T 精度。
     *
     * @param[in] n 数量。
     *
     * @param[in] x 输入。
     *
     * @param[in] bad 状态。
     * @pre 设备数组有效。
     *
     * @note 无。
     *
     * @code
     * finiteKernel(n,x,bad);
     * @endcode
     */
    void finiteKernel(std::size_t n, const float* x, int* bad);
    void finiteKernel(std::size_t n, const double* x, int* bad);

} // namespace emberfield::operators::checks
