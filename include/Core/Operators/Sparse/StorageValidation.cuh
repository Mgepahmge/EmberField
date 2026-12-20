/**
 * @file include/Core/Operators/Sparse/StorageValidation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 派发设备 CSR 结构检查。
 *
 * @details 入口按索引宽度选择检查 kernel，把不合法的偏移或列号写进状态标志。调用方须在读取状态前完成同步。
 */
/**
 * @namespace emberfield::operators::storage
 * @brief 检查设备侧索引和存储边界。
 */

#pragma once
#include <cstddef>

namespace emberfield::operators::storage {
    /*!
     * @brief 检查 CSR 偏移和列号是否描述给定形状内的有效存储。
     *
     * @details 根据 wide 将原始缓冲解释为 32 位或 64 位结构索引。每块 256
     * 线程，零行仍启动一块检查唯一哨兵偏移。验证首尾偏移、行区间和列范围，通过 bad
     * 汇报。调用方保证真实容量及计数可表示。
     *
     * 本入口向默认流提交，调用方预先清零状态，检查启动并在回读前等待完成。
     *
     * @param[in] rows 矩阵行数。
     * @param[in] columns 矩阵列数。
     * @param[in] count 列索引数组的存储条目数。
     * @param[in] offsets 可访问的 rows+1 个设备偏移。
     * @param[in] indices 可访问的 count 个设备列号。
     * @param[in] wide 为真时读取 64 位结构索引，否则读取 32 位索引。
     * @param[in,out] bad 检查前清零的设备状态字。
     * @pre 真实设备数组具有上述容量，count 可由所选索引类型表示。
     */
    void validate(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets, const void* indices,
                  bool wide, int* bad);
} // namespace emberfield::operators::storage
