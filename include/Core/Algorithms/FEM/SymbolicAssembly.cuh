/**
 * @file include/Core/Algorithms/FEM/SymbolicAssembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用输出及并查集工作区构建规范CSR和局部槽映射。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/DataStructure/FEM/Assembly.cuh>
#include <span>
#include <utility>
namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::AssemblyCounts
     * @brief 符号展开计数，决定Backend分配容量。
     * @code
     * auto counts=countAssembly(n,stencils,limits);
     * @endcode
     */
    struct AssemblyCounts {
        std::size_t matrix_, //!< 全部局部矩阵条目数。
            vector_; //!< 全部局部向量条目数。
    };
    /*!
     * @brief 查询并校验符号展开规模。
     * @param[in] n 全局维度。
     * @param[in] stencils 只读有序局部编号。
     * @param[in] limits 正预算。
     * @pre 无并发修改。
     * @return 合法展开条目数。
     * @throws std::invalid_argument 维度、预算、空模板非法。
     * @throws std::out_of_range 编号越界。
     * @throws std::length_error 规模溢出或超预算。
     * @code
     * auto counts=countAssembly(n,stencils,limits);
     * @endcode
     */
    AssemblyCounts countAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                                 assembly::AssemblyLimits limits);
    /*!
     * @brief 在借用排序scratch中验证局部DOF唯一性。
     * @param[in] stencils 已计数的模板。
     * @param[in] scratch 不短于最大模板的可写数组。
     * @pre 不与模板交叠。
     * @note 无；重复编号invalid_argument，scratch允许改变。
     * @code
     * validateStencilUniqueness(stencils,scratch);
     * @endcode
     */
    void validateStencilUniqueness(std::span<const assembly::DofList> stencils, std::span<std::uint64_t> scratch);
    /*!
     * @brief 原位生成坐标、排序并去重。
     * @param[in] n 维度。
     * @param[in] stencils 已校验模板。
     * @param[in,out] coordinates 可写坐标工作区。
     * @pre 工作区长度为n+matrix条目数且计数已检查。
     * @return 唯一坐标前缀长度。
     * @code
     * auto nnz=assemblyCoordinates(n,stencils,coordinates);
     * @endcode
     */
    std::size_t assemblyCoordinates(std::size_t n, std::span<const assembly::DofList> stencils,
                                    std::span<std::pair<assembly::Index, assembly::Index>> coordinates);
    /**
     * @struct emberfield::algorithms::fem::AssemblyOutput
     * @brief 可写符号结果视图及并查集工作区，所有存储由Backend持有。
     * @code
     * AssemblyOutput output{rp,ci,slots,mo,vo,components,parent,labels};
     * @endcode
     */
    struct AssemblyOutput {
        std::span<assembly::Index> offsets_, //!< 长度为自由度数加一的 CSR 行偏移。
            columns_, //!< 规范 CSR 列号。
            slots_; //!< 局部矩阵到全局数值数组的槽。
        std::span<std::size_t> matrixOffsets_, //!< 各局部矩阵模板的前缀偏移。
            vectorOffsets_, //!< 各局部向量模板的前缀偏移。
            components_; //!< 每个自由度的连通分量。
        std::span<std::size_t> parent_, //!< 并查集父节点数组。
            labels_; //!< 临时分量标签数组。
    };
    /*!
     * @brief 填充规范CSR、局部槽、连通分量，输出全部原位写入。
     * @param[in] n 维度。
     * @param[in] stencils 模板。
     * @param[in] coordinates 排序唯一坐标。
     * @param[in] output 结果及scratch。
     * @pre 输入已计数校验，各输出长度精确匹配，不相互交叠；coordinates含全对角。
     * @return 分量总数；不分配数组。
     * @code
     * auto components=fillAssembly(n,stencils,coordinates,output);
     * @endcode
     */
    std::size_t fillAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                             std::span<const std::pair<assembly::Index, assembly::Index>> coordinates,
                             AssemblyOutput output);
} // namespace emberfield::algorithms::fem
