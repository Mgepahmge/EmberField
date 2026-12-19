/**
 * @file include/Core/Kernel/Sparse/CsrIndex.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 读取设备 CSR 索引。
 *
 * @details 提供按运行时索引宽度读取行偏移及列号的 device 辅助函数。
 * FSAI 与局部块计算可通过同一入口消费有符号 32 位或 64 位结构数组。
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace emberfield::kernels::sparse {
    /*!
     * @brief 从原始设备缓冲读取一个 32 位或 64 位 CSR 索引。
     *
     * @details 从原始字节地址按 i 和索引宽度定位元素，复制到本地有符号整数，
     * 再转为 std::size_t，用于设备侧数组寻址和索引比较。
     *
     * @param[in] p 设备结构数组首地址。
     * @param[in] i 零基元素位置，以索引元素为单位。
     * @param[in] wide 为真时读取 std::int64_t，否则读取 std::int32_t。
     * @pre p 指向设备可读的有效数组，索引宽度与实际表示一致，i 在数组范围内。
     * @pre 待读值非负且能由 std::size_t 表示。
     * @return 转换为 std::size_t 的索引值。
     */
    __device__ inline std::size_t indexAt(const void* p, std::size_t i, bool wide) {
        if (wide) {
            std::int64_t v;
            memcpy(&v, static_cast<const unsigned char*>(p) + i * 8, 8);
            return static_cast<std::size_t>(v);
        }
        std::int32_t v;
        memcpy(&v, static_cast<const unsigned char*>(p) + i * 4, 4);
        return static_cast<std::size_t>(v);
    }
} // namespace emberfield::kernels::sparse
