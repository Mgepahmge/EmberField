/**
 * @file include/Core/DataStructure/FEM/Assembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义符号组装的模板、索引和规模限制。
 *
 * @details 局部模板由有序全局自由度组成，展开后的 CSR
 * 使用带符号行偏移和列索引。预算分别限制未知量、模板、局部条目和规范非零数。
 */
#pragma once
#include <cstdint>
#include <vector>

namespace emberfield::assembly {
    using Index = std::int64_t; //!< CSR行偏移和列索引。
    using DofList = std::vector<std::uint64_t>; //!< 一个局部模板的有序全局编号。

    /**
     * @struct emberfield::assembly::AssemblyLimits
     * @brief 为符号组装设置结构规模上限。
     *
     * @details 四个上限均为正整数，单位为条目数。局部展开量为各模板自由度数的平方之和，
     * 在合并重复全局坐标前检查。规范 CSR 的预算包括组装补齐的对角槽，
     * 以及后续数值为零的结构槽。两个条目预算分别约束展开和最终结构。
     */
    struct AssemblyLimits {
        std::size_t maxDofs_{10000000}; //!< 全局未知量上限。
        std::size_t maxStencils_{10000000}; //!< 局部模板数上限。
        std::size_t maxLocalEntries_{64000000}; //!< 所有局部方阵条目合计上限。
        std::size_t maxNonzeros_{64000000}; //!< 规范CSR条目上限，包含显式零。
    };

} // namespace emberfield::assembly
