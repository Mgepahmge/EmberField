/**
 * @file include/Backend/FEM/Assembly/Plan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供有限元符号组装计划及其构建入口。
 *
 * @details
 * Backend 持有符号图、模板和散入槽位。构建入口按预算准备临时数组，再调用 Core 生成规范 CSR
 * 并标记自由度的拓扑连通分量。数值组装沿计划中的同一套编号消费局部矩阵和载荷。
 */
#pragma once
#include <Core/DataStructure/FEM/Assembly.cuh>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

/**
 * @brief 提供局部贡献到全局规范稀疏结构的独立组装。
 */
namespace emberfield::assembly {
    class AssemblyPlan;
    /*!
     * @brief 从有序自由度模板构建全局 CSR 图和数值散入索引。
     *
     * @details
     * 先检查全局维度、模板数、条目展开规模及编号范围，再验证各模板内部的自由度唯一性。模板本身及模板内自由度保留输入次序。每个长度为
     * m 的模板贡献 m² 个候选坐标，另为每行预留对角坐标，包含没有任何局部贡献的自由度。
     *
     * @par 坐标归并与预算
     * Core 将候选按行、列排序去重，检查规范坐标数量后，填充行偏移、列索引和逐条目的 CSR 槽映射。maxLocalEntries_
     * 限制去重前的局部矩阵展开，maxNonzeros_ 限制去重后的全局结构。两个模板可共同指向一个 CSR
     * 槽。模板列表为空时仍可构建纯对角符号图。
     *
     * @par 发布与后续使用
     * 算法按模板中的共现关系连接自由度，为符号图提供独立的分量标签。所有表构建完成后发布只读计划。数值组装可复用相同计划，但须按原模板与局部条目次序提供数值。
     *
     * @param[in] dofCount 全局自由度总数，须为正。
     * @param[in] stencils 按数值组装顺序排列的模板，单个模板至少含一个自由度。
     * @param[in] limits 全局自由度、模板、局部矩阵条目和全局非零槽的上限。
     * @return 拥有结构、模板、映射与分量标签的共享只读计划。
     * @throws std::invalid_argument 零维度、零预算、空模板或模板内自由度重复。
     * @throws std::out_of_range 模板中的自由度超出全局范围。
     * @throws std::length_error 预算不足或坐标长度、编号超出可表示范围。
     */
    [[nodiscard]] std::shared_ptr<const AssemblyPlan>
    buildAssemblyPlan(std::size_t dofCount, std::span<const DofList> stencils, AssemblyLimits limits = {});
    /**
     * @class emberfield::assembly::AssemblyPlan
     * @brief 保存主机侧符号结构、原始模板、条目映射和连通分量。
     *
     * @details
     * 构建入口复制模板并返回共享只读计划。全局矩阵拥有每个自由度的对角槽，每行列索引严格升序。rowOffsets() 及 columns()
     * 共同描述固定稀疏图，矩阵实际数值由后续累加器持有。
     *
     * @par 局部条目布局
     * 设第 e 个模板有 m 个自由度。matrixOffsets()[e] 与下一偏移之间恰好有 m² 个槽映射，条目 q = i × m + j 对应该模板第
     * i 和第 j 个自由度组成的坐标。vectorOffsets() 对应长度为 m 的载荷段，第 i 项的全局目标直接取模板的第 i
     * 个自由度。不同模板的条目可以对应同一目标。
     *
     * @par 分量与复用
     * components()[d] 给出自由度 d
     * 所在的零基连通分量。孤立自由度也取得分量，数值为零的条目仍属于符号结构。替换局部矩阵和载荷时可复用原计划，修改模板顺序、编号或局部尺寸时重新构建。原输入模板离开作用域后，计划仍拥有各查询使用的存储。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <stdexcept>
     *
     * emberfield::assembly::Index sharedDiagonalSlot() {
     *     using namespace emberfield::assembly;
     *     const std::vector<DofList> stencils{{0, 1}, {1, 2}};
     *     const auto plan = buildAssemblyPlan(3, stencils);
     *     const auto firstDiagonal = plan->matrixOffsets()[0] + 3;
     *     const auto secondDiagonal = plan->matrixOffsets()[1];
     *     const auto slot = plan->matrixSlots()[firstDiagonal];
     *     if (slot != plan->matrixSlots()[secondDiagonal]) {
     *         throw std::logic_error("两个模板应共享自由度 1 的对角槽");
     *     }
     *     return slot;
     * }
     * @endcode
     */
    class AssemblyPlan {
    public:
        /*!
         * @brief 查询全局矩阵阶数。
         * @return 全局自由度总数。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return offsets_.size() - 1; }
        /*!
         * @brief 借用原始模板序列。
         * @return 按构建输入顺序保存的模板数组引用。
         */
        [[nodiscard]] const std::vector<DofList>& stencils() const noexcept { return stencils_; }
        /*!
         * @brief 借用 CSR 行偏移。
         * @return 长度为全局自由度数加一的数组引用，末项为列索引数组长度。
         */
        [[nodiscard]] const std::vector<Index>& rowOffsets() const noexcept { return offsets_; }
        /*!
         * @brief 借用规范 CSR 的列索引。
         * @return 行内唯一且升序的全局列号数组引用。
         */
        [[nodiscard]] const std::vector<Index>& columns() const noexcept { return columns_; }
        /*!
         * @brief 查询局部方阵的平铺偏移。
         * @return 长度为模板数加一的平方宽度前缀和数组引用。
         */
        [[nodiscard]] const std::vector<std::size_t>& matrixOffsets() const noexcept { return matrixOffsets_; }
        /*!
         * @brief 查询局部载荷的平铺偏移。
         * @return 长度为模板数加一的模板宽度前缀和数组引用。
         */
        [[nodiscard]] const std::vector<std::size_t>& vectorOffsets() const noexcept { return vectorOffsets_; }
        /*!
         * @brief 借用局部方阵条目到全局 CSR 的映射。
         * @return 与所有行主序局部方阵条目逐项对应的 CSR 数值槽引用。
         */
        [[nodiscard]] const std::vector<Index>& matrixSlots() const noexcept { return matrixSlots_; }
        /*!
         * @brief 查询逐自由度的分量编号。
         * @return 长度等于全局阶数的零基标签数组引用。
         */
        [[nodiscard]] const std::vector<std::size_t>& components() const noexcept { return components_; }
        /*!
         * @brief 查询自由度共现图的分量总数。
         * @return 包括孤立自由度在内的分量数。
         */
        [[nodiscard]] std::size_t componentCount() const noexcept { return componentCount_; }

    private:
        AssemblyPlan() = default; //!< 工厂候选。
        friend std::shared_ptr<const AssemblyPlan> buildAssemblyPlan(std::size_t dofCount,
                                                                     std::span<const DofList> stencils,
                                                                     AssemblyLimits limits);
        std::vector<DofList> stencils_; //!< 原始模板序及局部编号。
        std::vector<Index> offsets_; //!< 规范CSR行偏移。
        std::vector<Index> columns_; //!< 行内唯一有序列。
        std::vector<std::size_t> matrixOffsets_; //!< 平铺局部方阵偏移。
        std::vector<std::size_t> vectorOffsets_; //!< 平铺局部向量偏移。
        std::vector<Index> matrixSlots_; //!< 局部方阵条目到全局CSR位置。
        std::vector<std::size_t> components_; //!< 每DOF的共现连通分量。
        std::size_t componentCount_{}; //!< 连通分量总数。
    };
} // namespace emberfield::assembly
