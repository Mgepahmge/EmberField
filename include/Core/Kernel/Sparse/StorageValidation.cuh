/**
 * @file include/Core/Kernel/Sparse/StorageValidation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现设备 CSR 存储合法性检查。
 *
 * @details 面向 CSR 存储层检查首尾偏移、各行合法区间及列号范围。该入口建立后续操作可安全读取 CSR 的结构条件，适用于 32
 * 位或 64 位索引和矩形矩阵。
 */
/**
 * @namespace emberfield::kernels::storage
 * @brief 检查设备侧索引和存储边界。
 */

#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>

namespace emberfield::kernels::storage {
    /*!
     * @brief 检查 CSR 偏移和列号是否描述给定形状内的有效存储。
     *
     * @details 区间及列范围验证保护后续采用原始偏移访问数据的设备操作。
     *
     * @par 检查顺序
     * 全局编号零检查 offsets[0]==0 和 offsets[rows]==count。每个有效行线程先检查本行起点非负、终点不小于起点且不超过
     * count。区间非法则报告后直接退出该行，避免读取无效条目，区间有效时才逐项检查列号在 [0,columns) 内。
     *
     * @par 边界与结果
     * 空行区间可通过。零行输入仍需至少一个线程检查唯一偏移，且该偏移依首尾条件只能为零。列允许重复或无序，本阶段只建立结构安全性。所有错误通过一个预先清零的设备标志汇总。调用者保证真实数组容量和
     * count 可由 I 表示，并在同步回读状态后确认结果。总工作量在有效输入上为 O(rows+count)。
     *
     * @tparam I 满足 CsrIndex 的设备结构索引类型。
     * @param[in] rows 矩阵行数。
     * @param[in] columns 矩阵列数。
     * @param[in] count 列索引数组的存储条目数。
     * @param[in] offsets 可访问的 rows+1 个设备偏移。
     * @param[in] indices 可访问的 count 个设备列号。
     * @param[in,out] bad 检查前清零的设备状态字。
     * @pre 一维网格覆盖所有行并至少启动一个线程，count 可由 I 精确表示。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
