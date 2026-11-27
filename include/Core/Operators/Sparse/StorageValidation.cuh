/** @file StorageValidation.cuh @brief 验证借用CSR数组并写入状态，不分配资源。 */
#pragma once
#include <cstddef>
namespace emberfield::operators::storage {
    /** @brief 检查结构。@param rows 行。@param columns 列。@param count 非零数。
     * @param offsets 偏移。@param indices 列索引。@param wide 宽索引。@param bad 设备状态输出。
     * @pre 同设备有效数组，bad已清零。@note 无，异步启动；调用方检查启动及读取状态。
     * @code validate(n,n,nz,rp,ci,false,bad); @endcode */
    void validate(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets, const void* indices,
                  bool wide, int* bad);
} // namespace emberfield::operators::storage
