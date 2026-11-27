/** @file StorageValidation.cuh @brief 设备CSR索引不变量的计算核。 */
#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
namespace emberfield::kernels::storage {
    /** @brief 检查行区间及其列索引。@param rows 行数。@param columns 列数。@param count 非零数。
     * @param offsets 行偏移。@param indices 列索引。@param bad 错误标志。
     * @pre 当前设备、有效数组。@note 无返回值。@code validate<<<1,256>>>(n,n,nz,rp,ci,bad); @endcode */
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
