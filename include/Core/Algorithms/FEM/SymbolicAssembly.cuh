/** @file SymbolicAssembly.cuh @brief 借用输出及并查集工作区构建规范CSR和局部槽映射。 */
#pragma once
#include <Core/DataStructure/FEM/Assembly.cuh>
#include <span>
#include <utility>
namespace emberfield::algorithms::fem {
    /** @brief 符号展开计数，决定Backend分配容量。@code auto counts=countAssembly(n,stencils,limits); @endcode */
    struct AssemblyCounts {
        std::size_t matrix_, vector_; ///< 全部局部矩阵和向量条目。
    };
    /** @brief 查询并校验符号展开规模。
     * @param n 全局维度。@param stencils 只读有序局部编号。@param limits 正预算。
     * @pre 无并发修改。@return 合法展开条目数。
     * @throws std::invalid_argument 维度、预算、空模板非法。
     * @throws std::out_of_range 编号越界。@throws std::length_error 规模溢出或超预算。
     * @code auto counts=countAssembly(n,stencils,limits); @endcode */
    AssemblyCounts countAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                                 assembly::AssemblyLimits limits);
    /** @brief 在借用排序scratch中验证局部DOF唯一性。
     * @param stencils 已计数的模板。@param scratch 不短于最大模板的可写数组。
     * @pre 不与模板交叠。@note 无；重复编号invalid_argument，scratch允许改变。
     * @code validateStencilUniqueness(stencils,scratch); @endcode */
    void validateStencilUniqueness(std::span<const assembly::DofList> stencils, std::span<std::uint64_t> scratch);
    /** @brief 原位生成坐标、排序并去重。
     * @param n 维度。@param stencils 已校验模板。@param coordinates 可写坐标工作区。
     * @pre 工作区长度为n+matrix条目数且计数已检查。@return 唯一坐标前缀长度。
     * @code auto nnz=assemblyCoordinates(n,stencils,coordinates); @endcode */
    std::size_t assemblyCoordinates(std::size_t n, std::span<const assembly::DofList> stencils,
                                    std::span<std::pair<assembly::Index, assembly::Index>> coordinates);
    /** @brief 可写符号结果视图及并查集工作区，所有存储由Backend持有。
     * @code AssemblyOutput output{rp,ci,slots,mo,vo,components,parent,labels}; @endcode */
    struct AssemblyOutput {
        std::span<assembly::Index> offsets_, columns_, slots_; ///< N+1偏移、nnz列号、局部条目槽。
        std::span<std::size_t> matrixOffsets_, vectorOffsets_, components_; ///< 模板前缀和及N个分量。
        std::span<std::size_t> parent_, labels_; ///< N个并查集节点和标签scratch。
    };
    /** @brief 填充规范CSR、局部槽、连通分量，输出全部原位写入。
     * @param n 维度。@param stencils 模板。@param coordinates 排序唯一坐标。@param output 结果及scratch。
     * @pre 输入已计数校验，各输出长度精确匹配，不相互交叠；coordinates含全对角。
     * @return 分量总数；不分配数组。@code auto components=fillAssembly(n,stencils,coordinates,output); @endcode */
    std::size_t fillAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                             std::span<const std::pair<assembly::Index, assembly::Index>> coordinates,
                             AssemblyOutput output);
} // namespace emberfield::algorithms::fem
