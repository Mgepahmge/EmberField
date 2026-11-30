/**
 * @file include/Core/Algorithms/FEM/SymbolicAssembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算全局 CSR 模式、条目映射及连通分量。
 *
 * @details 检查模板规模与重复自由度后，生成含全对角的有序坐标表，再把局部数值位置映射到规范
 * CSR。并查集按局部模板的编号共现关系生成连通分量。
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
     *
     * @details 以每个模板的自由度数 m 生成 m 个向量条目和 m²
     * 个矩阵条目。检查模板非空、自由度属于全局范围，并验证累计条目数量和尺寸转换是否适配符号组装预算。
     *
     * 返回值用于确定调用方应分配的坐标、局部槽和偏移容量。此时尚未检查同一模板中的重复自由度，分配排序暂存后用
     * validateStencilUniqueness 补齐该检查。
     *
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
     *
     * @details
     * 逐模板将自由度拷贝到同一块借用暂存，排序该模板对应的前缀并检查相邻元素。重复自由度意味着局部基函数无法按预期映射，立即拒绝符号计划。
     *
     * 保持模板的原始局部顺序，用于后续行主序散布。暂存长度至少等于最大模板，失败后暂存可以被覆盖并重新使用。
     *
     * @param[in,out] scratch 可覆盖的主机暂存，长度至少为最大局部模板的自由度数。
     * @throws std::invalid_argument 模板中出现重复的自由度。
     *
     * @param[in] stencils 已计数的模板。
     * @pre 不与模板交叠。
     * @note 无；重复编号invalid_argument，scratch允许改变。
     * @code
     * validateStencilUniqueness(stencils,scratch);
     * @endcode
     */
    void validateStencilUniqueness(std::span<const assembly::DofList> stencils, std::span<std::uint64_t> scratch);
    /*!
     * @brief 原位生成坐标、排序并去重。
     *
     * @details
     * 先为每个全局自由度写入一个自坐标，再逐模板写入局部自由度的全部有序对。排序使行及列按升序排列，归并重复坐标后得到唯一前缀。
     *
     * 对角即使未被任何模板访问也保留，从而为后续约束消元预留槽位。调用者将返回长度用于截取有效坐标，其余暂存不参与 CSR
     * 构造。
     *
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
     *
     * @details
     * 由排序后的唯一坐标写入行指针和有序列号。逐模板按原始自由度次序构建矩阵及向量偏移，并为每个局部矩阵条目查找对应的全局
     * CSR 槽位。
     *
     * 用并查集合并局部模板内共同出现的自由度，再为连通分量生成紧凑标签。未出现在模板中的自由度仍有独立分量。输出跨度由调用方持有，经成功写入后可立即用于构造装配计划。
     *
     * @param[in,out] output 借用待填充的结果字段和可覆盖的并查集暂存。
     *
     * @param[in] n 维度。
     * @param[in] stencils 模板。
     * @param[in] coordinates 排序唯一坐标。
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
