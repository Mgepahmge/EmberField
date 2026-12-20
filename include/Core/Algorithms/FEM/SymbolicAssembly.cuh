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
     * @brief 记录所有局部模板展开后需要的矩阵条目数和向量条目数。
     *
     * @details 长度为 m 的模板分别贡献 m² 和 m 项。矩阵计数包含映射到相同全局槽的重复贡献，
     * 因此可以用来分配局部矩阵槽表。为完整对角显式加入的 n 个坐标由坐标暂存另行计入。
     * @see emberfield::algorithms::fem::countAssembly
     */
    struct AssemblyCounts {
        std::size_t matrix_, //!< 全部局部矩阵条目数。
            vector_; //!< 全部局部向量条目数。
    };

    /*!
     * @brief 在分配符号工作区前核对自由度、模板和局部展开规模。
     *
     * @details 先检查全局行数和各项预算，再遍历模板。对长度 m 的模板在乘法前核对矩阵条目预算，
     * 累加 m² 个矩阵条目和 m 个向量条目，并检查每个全局编号。最后确认包含 n 个显式对角的
     * 坐标候选表可以用 size_t 表示其字节数。开销随模板数和局部自由度总数线性增长。
     *
     * @par 分阶段检查
     * 重复的局部自由度由 validateStencilUniqueness 拒绝。maxNonzeros_ 在此用于检查完整对角的
     * 最小规模，真正的全局 CSR 条目数须在 assemblyCoordinates 去重之后由调用方另行检查。
     * 空模板集合合法，此时局部计数均为零，后续仍可构造全对角模式。
     *
     * @param[in] n 正的全局维度。
     * @param[in] stencils 按装配顺序排列的局部模板。每个模板至少有一个编号。
     * @param[in] limits 各项均为正的装配预算。
     * @return 可用于分配局部槽表、向量条目表和坐标暂存的计数。
     * @throws std::invalid_argument 全局维度或预算为零，或存在空模板。
     * @throws std::length_error 超过规模预算，或索引、计数及坐标暂存字节数无法表示。
     * @throws std::out_of_range 模板中有不属于 [0,n) 的自由度。
     * @see emberfield::algorithms::fem::assemblyCoordinates
     */
    AssemblyCounts countAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                                 assembly::AssemblyLimits limits);
    /*!
     * @brief 使用同一段宿主暂存逐个拒绝包含重复自由度的模板。
     *
     * @details 将当前模板完整复制到暂存前缀，对该前缀排序并检查相邻值。
     * 原模板的局部顺序仍用于展开方阵；暂存可跨模板重复使用，所需容量仅为最大模板长度。
     * 对长度 m 的模板，检查包含 O(m log m) 次量级的比较。
     *
     * @param[in] stencils 计数阶段已经核对的局部编号模板。
     * @param[out] scratch 可覆盖的主机暂存，长度至少为最大模板长度。
     * @pre 暂存与模板数组独立。
     * @throws std::invalid_argument 某个模板中出现重复自由度。此前的暂存内容可能已被覆盖。
     */
    void validateStencilUniqueness(std::span<const assembly::DofList> stencils, std::span<std::uint64_t> scratch);
    /*!
     * @brief 枚举并归并装配所需的全局矩阵坐标。
     *
     * @details 先写入所有 (i,i)，再按每个模板的局部顺序枚举有序自由度对。
     * 排序按全局行号、列号依次比较，再压缩相同的坐标。这样多个局部矩阵可以引用同一个全局槽，
     * 并且每一行都保留对角位置，包括未出现在任何模板中的自由度。
     * 对 K 个坐标候选，比较排序的时间复杂度为 O(K log K)。
     *
     * @param[in] n 全局自由度数。
     * @param[in] stencils 已通过范围与唯一性校验的模板。
     * @param[out] coordinates 长度为 n 加上各模板长度平方之和的工作区。
     * @pre 输入及暂存容量已由 countAssembly 核对。
     * @return 排序去重后的有效前缀长度。前缀之后的旧位置可丢弃。
     * @see emberfield::algorithms::fem::fillAssembly
     */
    std::size_t assemblyCoordinates(std::size_t n, std::span<const assembly::DofList> stencils,
                                    std::span<std::pair<assembly::Index, assembly::Index>> coordinates);

    /**
     * @struct emberfield::algorithms::fem::AssemblyOutput
     * @brief 将 CSR 模式、局部槽、连通结果及并查集暂存借给符号填表算法。
     *
     * @details 对 n 个全局自由度、k 个模板、z 个唯一坐标和 m 个局部矩阵条目，
     * offsets_ 长度为 n+1，columns_ 长度为 z，slots_ 长度为 m。
     * matrixOffsets_ 与 vectorOffsets_ 的长度均为 k+1，各差值为对应模板的局部矩阵与向量条目数。
     * components_、parent_ 和 labels_ 各有 n 项。前者是保留结果，后两者是调用内的并查集暂存。
     *
     * @par 使用示例
     * uniqueCoordinates 是已去重的有效前缀。各数组由调用方按上述长度分配。
     * @code{.cpp}
     * AssemblyOutput output{offsets, columns, slots, matrixOffsets, vectorOffsets, components, parent, labels};
     * const auto componentCount = fillAssembly(n, stencils, uniqueCoordinates, output);
     * // 发布 offsets、columns、slots 及分量结果后，parent 和 labels 可以复用。
     * @endcode
     * @see emberfield::algorithms::fem::fillAssembly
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
     * @brief 从规范坐标填充 CSR、局部矩阵槽表以及自由度连通分量。
     *
     * @details 先按行统计坐标并求前缀和，得到 CSR 行偏移，列号按已排序顺序写入。
     * 对每个模板，依次枚举其行主序局部矩阵条目，在对应全局行二分查找列号并记录全局槽。
     * 矩阵和向量前缀分别累计 m² 和 m。局部自由度模板的排列决定局部条目到槽的映射。
     *
     * @par 连通分量
     * 每个自由度起初自成一组。同一模板内的编号与首个编号合并，查询根时压缩路径。
     * 最后按全局编号遍历，在首次遇到某分量时分配连续标签。未出现在模板中的编号仍有独立分量。
     * 此处的连通性由局部模板决定，与以后散布到 CSR 的数值是否为零无关。
     *
     * @param[in] n 全局自由度数。
     * @param[in] stencils 与坐标枚举阶段完全相同的有序模板。
     * @param[in] coordinates 只包含有效前缀的有序唯一坐标。
     * @param[out] output 借用的 CSR、槽表、偏移、分量及并查集暂存，见 AssemblyOutput 的尺寸约定。
     * @pre 坐标覆盖全部显式对角与局部矩阵条目。各输出数组容量符合约定，并与其他输入输出独立。
     * @return 分量数。输出编号从零开始。
     * @note 函数按契约写入借用数组，无额外数组分配。
     *
     * @par 使用示例
     * 两个模板共享自由度 1。自由度 3 未参与模板，仍有对角条目和独立分量。
     * @code{.cpp}
     * const std::size_t n = 4;
     * const std::array<emberfield::assembly::DofList, 2> stencils{{{0, 1}, {1, 2}}};
     * const emberfield::assembly::AssemblyLimits limits{};
     * const auto counts = countAssembly(n, stencils, limits);
     * std::array<std::uint64_t, 2> scratch{};
     * validateStencilUniqueness(stencils, scratch);
     *
     * using Index = emberfield::assembly::Index;
     * std::vector<std::pair<Index, Index>> candidates(n + counts.matrix_);
     * const auto nonzeros = assemblyCoordinates(n, stencils, candidates);
     * if (nonzeros > limits.maxNonzeros_) {
     *     throw std::length_error("CSR 超出预算");
     * }
     * const auto coordinates = std::span(candidates).first(nonzeros);
     *
     * std::vector<Index> offsets(n + 1);
     * std::vector<Index> columns(nonzeros);
     * std::vector<Index> slots(counts.matrix_);
     * std::vector<std::size_t> matrixOffsets(stencils.size() + 1);
     * std::vector<std::size_t> vectorOffsets(stencils.size() + 1);
     * std::vector<std::size_t> components(n);
     * std::vector<std::size_t> parent(n);
     * std::vector<std::size_t> labels(n);
     * AssemblyOutput output{offsets, columns, slots, matrixOffsets, vectorOffsets, components, parent, labels};
     * const auto componentCount = fillAssembly(n, stencils, coordinates, output);
     * // nonzeros 为 8，slots[3] 与 slots[4] 同为 3，componentCount 为 2。
     * @endcode
     */
    std::size_t fillAssembly(std::size_t n, std::span<const assembly::DofList> stencils,
                             std::span<const std::pair<assembly::Index, assembly::Index>> coordinates,
                             AssemblyOutput output);
} // namespace emberfield::algorithms::fem
