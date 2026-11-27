/**
 * @file include/Core/DataStructure/FEM/Assembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 符号组装的索引、输入模板与规模预算。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
#include <cstdint>
#include <vector>
namespace emberfield::assembly {
    using Index = std::int64_t; //!< CSR行偏移和列索引。
    using DofList = std::vector<std::uint64_t>; //!< 一个局部模板的有序全局编号。
    /**
     * @struct emberfield::assembly::AssemblyLimits
     * @brief 控制符号展开规模的计数预算。
     * @code
     * AssemblyLimits limits; limits.maxDofs_=10000;
     * @endcode
     */
    struct AssemblyLimits {
        std::size_t maxDofs_{10000000}; //!< 全局未知量上限。
        std::size_t maxStencils_{10000000}; //!< 局部模板数上限。
        std::size_t maxLocalEntries_{64000000}; //!< 所有局部方阵条目合计上限。
        std::size_t maxNonzeros_{64000000}; //!< 规范CSR条目上限，包含显式零。
    };

} // namespace emberfield::assembly
