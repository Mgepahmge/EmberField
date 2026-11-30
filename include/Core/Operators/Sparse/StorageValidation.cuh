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
     * @brief 检查结构。
     * @param[in] rows 行。
     * @param[in] columns 列。
     * @param[in] count 非零数。
     * @param[in] offsets 偏移。
     * @param[in] indices 列索引。
     * @param[in] wide 宽索引。
     * @param[in] bad 设备状态输出。
     * @pre 同设备有效数组，bad已清零。
     * @note 无，异步启动；调用方检查启动及读取状态。
     * @code
     * validate(n,n,nz,rp,ci,false,bad);
     * @endcode
     */
    void validate(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets, const void* indices,
                  bool wide, int* bad);
} // namespace emberfield::operators::storage
