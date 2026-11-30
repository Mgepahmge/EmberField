/**
 * @file include/Backend/FEM/Assembly/Plan.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立有序局部模板到规范全局稀疏结构的符号计划。
 *
 * @details 计划保存 CSR
 * 模式、矩阵和载荷条目的局部偏移、全局写入槽及自由度连通分量。符号构造先核对规模，再为候选结果和并查集分配所需存储。
 *
 * 计划可由多个数值阶段共享。改变离散编号、局部模板或其顺序后应重新构造计划，使后续条目仍对应正确的全局位置。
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
     * @brief 从有序自由度模板构造固定 CSR 和组装位置。
     *
     * @details
     * 先计数并检查模板、局部条目和预估设备结构规模，然后由 Core 生成全对角的规范坐标。候选分配 CSR
     * 行偏移、列、局部槽、向量偏移及连通分量数组， 最后以同一模板顺序填充。
     *
     * 模板自身的局部顺序决定每个矩阵或载荷条目的解释方式。返回对象共享只读，多个累加器可依据相同计划独立创建各自的数值缓冲。
     * @param[in] dofCount 全局维度。
     * @param[in] stencils 每个局部模板的有序编号。
     * @param[in] limits 正预算。
     * @pre 模板内编号唯一且小于dofCount。
     * @return 共享只读计划；不调用CUDA。
     * @throws std::invalid_argument 零维度、重复编号或非法预算。
     * @throws std::out_of_range 编号越界。
     * @throws std::length_error 计数/索引超限。
     *
     * @code{.cpp}
     * const auto plan = buildAssemblyPlan(dofs, stencils, limits);
     * @endcode
     */
    [[nodiscard]] std::shared_ptr<const AssemblyPlan>
    buildAssemblyPlan(std::size_t dofCount, std::span<const DofList> stencils, AssemblyLimits limits = {});
    /**
     * @class emberfield::assembly::AssemblyPlan
     * @brief 组合持有规范CSR图、局部条目槽映射及编号共现连通分量。
     * @details 所有索引保持64位；持久内存O(N+nnz+局部条目)。
     * 仅工厂构造成功对象，复制拥有独立数组，移动后仅可析构或赋值。
     *
     * @par 局部到全局的映射
     * 构建阶段收集有序局部自由度所贡献的全局坐标，行内排序去重并保留对角，然后计算各局部矩阵条目的 CSR
     * 数值位置。前缀偏移定位每个模板对应的槽序列。
     *
     * @par 复用条件
     * 局部模板的自由度内容及次序与全局维数共同决定映射。材料和载荷只改变数值时可以复用。若空间编号或模板次序变化，应重新建立计划。
     *
     * @par 使用示例
     * @code{.cpp}
     * auto slot = p->matrixSlots()[p->matrixOffsets()[e]];
     * @endcode
     */
    class AssemblyPlan {
    public:
        /*!
         * @brief 全局维度，无参数无前提。
         * @return N。
         * @code{.cpp}
         * auto n = p.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return offsets_.size() - 1; }
        /*!
         * @brief 模板数，无参数无前提。
         * @return 模板数。
         * @code{.cpp}
         * auto e = p.stencils().size();
         * @endcode
         */
        [[nodiscard]] const std::vector<DofList>& stencils() const noexcept { return stencils_; }
        /*!
         * @brief 行偏移，无参数无前提。
         * @return 只读数组。
         * @code{.cpp}
         * auto& r = p.rowOffsets();
         * @endcode
         */
        [[nodiscard]] const std::vector<Index>& rowOffsets() const noexcept { return offsets_; }
        /*!
         * @brief 列索引，无参数无前提。
         * @return 只读数组。
         * @code{.cpp}
         * auto& c = p.columns();
         * @endcode
         */
        [[nodiscard]] const std::vector<Index>& columns() const noexcept { return columns_; }
        /*!
         * @brief 矩阵模板偏移，无参数无前提。
         * @return 局部宽度平方前缀和。
         * @code{.cpp}
         * auto& x = p.matrixOffsets();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& matrixOffsets() const noexcept { return matrixOffsets_; }
        /*!
         * @brief 向量模板偏移，无参数无前提。
         * @return 局部宽度前缀和。
         * @code{.cpp}
         * auto& x = p.vectorOffsets();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& vectorOffsets() const noexcept { return vectorOffsets_; }
        /*!
         * @brief 局部矩阵槽映射，无参数无前提。
         * @return 平铺局部条目对应CSR位置。
         * @code{.cpp}
         * auto& x = p.matrixSlots();
         * @endcode
         */
        [[nodiscard]] const std::vector<Index>& matrixSlots() const noexcept { return matrixSlots_; }
        /*!
         * @brief 逐DOF分量编号，无参数无前提。
         * @return 稠密0起编号。
         * @code{.cpp}
         * auto& x = p.components();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& components() const noexcept { return components_; }
        /*!
         * @brief 分量数，无参数无前提。
         * @return 包含孤立DOF的分量数。
         * @code{.cpp}
         * auto n = p.componentCount();
         * @endcode
         */
        [[nodiscard]] std::size_t componentCount() const noexcept { return componentCount_; }

    private:
        AssemblyPlan() = default; //!< 工厂候选。
        friend std::shared_ptr<const AssemblyPlan> buildAssemblyPlan(std::size_t, std::span<const DofList>,
                                                                     AssemblyLimits);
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
