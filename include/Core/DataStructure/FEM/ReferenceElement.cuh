/**
 * @file include/Core/DataStructure/FEM/ReferenceElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义参考有限元及本地节点与侧的表示。
 *
 * @details 类型按几何族、阶数、基族区分参考元素，保存局部点和参考梯度数据的布局。侧映射表达参考迹顺序到母元的对应关系。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>

/**
 * @namespace emberfield::fem
 * @brief 提供参考有限元、求积规则和数值诊断类型。
 */
namespace emberfield::fem {
    /**
     * @enum BasisFamily
     * @brief 基函数族；当前仅支持连续节点型Lagrange。
     */
    enum class BasisFamily {
        ContinuousLagrange //!< 连续 Lagrange 形函数族。
    };

    /**
     * @struct emberfield::fem::ElementKey
     * @brief 标识参考拓扑、基函数族及场插值阶次的组合。
     *
     * @details 默认键选择连续 P1 三角形。阶次描述场的近似空间，
     * 网格几何阶次在物理映射准备时单独核对。
     */
    struct ElementKey {
        mesh::CellFamily family_{mesh::CellFamily::Triangle}; //!< 参考拓扑族。
        BasisFamily basisFamily_{BasisFamily::ContinuousLagrange}; //!< 插值族。
        unsigned order_{1}; //!< 场的插值阶次。
        bool operator==(const ElementKey&) const = default; //!< 完整键值比较。
    };

    /**
     * @class emberfield::fem::ReferenceElement
     * @brief 保存参考有限元的插值节点和侧自由度布局。
     *
     * @details 目录提供连续节点型 Lagrange 的 P1 三角形和四面体。
     * 参考插值节点是单位单纯形的顶点，依次为原点和各坐标轴上的单位点，
     * 顶点顺序同时是局部自由度顺序。物理积分阶段用同一顺序关联单元实际顶点和基函数值。
     *
     * @par 侧布局与借用
     * 每侧用一段有序母单元局部编号表示，侧偏移定位该段，编号可直接索引 interpolationPoints()。
     * 例如 P1 三角形第 2 侧含局部编号 2、0。该顺序用于迹参数化，实际外法向由物理几何计算。
     * 通过 referenceElement 获得的目录引用及其只读视图在进程生命周期内有效。
     *
     * @par 使用示例
     * @code{.cpp}
     * const ElementKey key{mesh::CellFamily::Triangle};
     * const auto& element = referenceElement(key);
     * const auto nodes = element.interpolationPoints();
     * const auto edge = element.facetLocalDofs(2);
     * const auto firstPoint = nodes[edge.front()];
     * // firstPoint 是第 2 侧首个参考节点，坐标为 (0, 1, 0)。
     * @endcode
     */
    class ReferenceElement {
    public:
        /*!
         * @brief 读取完整参考有限元键。
         * @return 拓扑、基族与阶次的组合。
         */
        [[nodiscard]] ElementKey key() const noexcept { return key_; }

        /*!
         * @brief 读取参考域维数。
         * @return 三角形为 2，四面体为 3。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 读取局部自由度数量。
         * @return 三角形为 3，四面体为 4。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return interpolationPoints_.size(); }

        /*!
         * @brief 借用按局部自由度编号排列的插值点。
         * @return 参考坐标的只读视图，有效期受本对象约束。
         */
        [[nodiscard]] std::span<const std::array<double, 3>> interpolationPoints() const noexcept {
            return interpolationPoints_;
        }

        /*!
         * @brief 读取局部侧数量。
         * @return 三角形为 3，四面体为 4。
         */
        [[nodiscard]] std::size_t facetCount() const noexcept { return facetOffsets_.size() - 1; }

        /*!
         * @brief 借用指定侧的有序母单元局部自由度表。
         *
         * @details 通过相邻两个侧偏移确定返回区间，三角形边含两个自由度，
         * 四面体面含三个自由度。表中顺序用于参考迹参数化。
         *
         * @param[in] localSide 零基局部侧号。
         * @return 指向本对象侧布局的只读视图。
         * @throws std::out_of_range 局部侧号达到或超过 facetCount()。
         */
        [[nodiscard]] std::span<const std::size_t> facetLocalDofs(std::size_t localSide) const;

    private:
        /*!
         * @brief 由参考目录建立一个固定布局项。
         * @param[in] key 拓扑族、基族和近似阶次。
         * @param[in] dimension 参考域维数。
         * @param[in] points 按局部自由度编号排列的参考插值点。
         * @param[in] offsets 侧分段边界，首项为零，末项等于 facets 长度。
         * @param[in] facets 按侧连接的母单元局部自由度编号。
         * @pre 目录提供与参考拓扑一致的有效布局。
         */
        ReferenceElement(ElementKey key, unsigned dimension, std::vector<std::array<double, 3>> points,
                         std::vector<std::size_t> offsets, std::vector<std::size_t> facets);
        friend const ReferenceElement& referenceElement(const ElementKey& key);
        ElementKey key_; //!< 完整有限元键。
        unsigned dimension_; //!< 参考维数。
        std::vector<std::array<double, 3>> interpolationPoints_; //!< 有序插值节点。
        std::vector<std::size_t> facetOffsets_; //!< 侧布局的行边界。
        std::vector<std::size_t> facetDofs_; //!< 各侧有序母单元DOF。
    };

    /**
     * @struct emberfield::fem::BasisTable
     * @brief 持有同一参考单元在多个点评估的基函数值与参考梯度。
     *
     * @details values_ 按点和局部自由度展开，长度为 pointCount_*dofCount_。
     * gradients_ 在每个点与自由度的组合后连续保存 dimension_ 个参考坐标分量。
     * 空点批次对应空数组。物理梯度由后续积分路径根据对应的几何逆映射计算。
     */
    struct BasisTable {
        std::size_t pointCount_{}; //!< 点数；允许为0。
        std::size_t dofCount_{}; //!< 每点的基函数数。
        unsigned dimension_{}; //!< 每梯度的分量数。
        std::vector<double> values_; //!< values[q*dofCount+a]。
        std::vector<double> gradients_; //!< gradients[(q*dofCount+a)*dimension+k]，参考梯度。
    };

    /*!
     * @brief 按完整键获取可复用的参考有限元目录项。
     * @param[in] key 支持连续 Lagrange 的 P1 三角形和四面体。
     * @return 目录对象的常量引用，进程生命周期内有效。
     * @throws std::invalid_argument 单元拓扑族、基族或阶次未注册。
     * @throws std::bad_alloc 初始化目录项时分配失败。
     */
    [[nodiscard]] const ReferenceElement& referenceElement(const ElementKey& key);
} // namespace emberfield::fem
