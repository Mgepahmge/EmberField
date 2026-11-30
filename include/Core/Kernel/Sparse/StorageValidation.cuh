/**
 * @file include/Core/Kernel/Sparse/StorageValidation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备 CSR 存储合法性检查。
 *
 * @details 检查行偏移的长度边界与单调关系，以及列索引是否落在允许范围内，供接管设备缓冲前验证结构。
 */
/**
 * @namespace emberfield::kernels::storage
 * @brief 检查设备侧索引和存储边界。
 */

#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
namespace emberfield::kernels::storage {
    /*!
     * @brief 检查行区间及其列索引。
     * @param[in] rows 行数。
     * @param[in] columns 列数。
     * @param[in] count 非零数。
     * @param[in] offsets 行偏移。
     * @param[in] indices 列索引。
     * @param[in] bad 错误标志。
     * @pre 当前设备、有效数组。
     * @note 无返回值。
     * @code
     * validate<<<1,256>>>(n,n,nz,rp,ci,bad);
     * @endcode
     */
    template <CsrIndex I>
    __global__ void validate(std::size_t rows, std::size_t columns, std::size_t count, const I* offsets,
                             const I* indices, int* bad) {
        const std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (row == 0 && (offsets[0] != 0 || offsets[rows] != static_cast<I>(count))) {
            atomicExch(bad, 1);
        }
        if (row >= rows) {
            return;
        }
        if (offsets[row] < 0 || offsets[row + 1] < offsets[row] || offsets[row + 1] > static_cast<I>(count)) {
            atomicExch(bad, 1);
            return;
        }
        for (I j = offsets[row]; j < offsets[row + 1]; ++j) {
            if (indices[j] < 0 || static_cast<std::size_t>(indices[j]) >= columns) {
                atomicExch(bad, 1);
            }
        }
    }

} // namespace emberfield::kernels::storage
