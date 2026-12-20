/**
 * @file include/Core/DataStructure/Mesh/Mesh.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义中立网格、连接及来源元数据。
 *
 * @details MeshData 汇集可编辑的节点、单元块、分类实体和附属关系。
 * Mesh 接管并验证数据，建立持久节点标签到内部连续索引的映射。
 */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

/**
 * @namespace emberfield::mesh
 * @brief 定义宿主网格、来源标识与离散拓扑表示。
 */
namespace emberfield::mesh {
    using Tag = std::uint64_t; //!< 来自网格来源的持久标签。
    using Index = std::size_t; //!< 当前网格内的连续宿主索引。

    /**
     * @struct emberfield::mesh::EntityKey
     * @brief 以维度和标签共同标识分类实体。同一标签可在不同维度中使用。
     */
    struct EntityKey {
        int dimension_{}; //!< 实体维度，0..3。
        std::int64_t tag_{}; //!< 非负实体标签。
        bool operator==(const EntityKey&) const = default; //!< 按维度和标签比较。
    };

    /**
     * @struct emberfield::mesh::OrientedEntity
     * @brief 记录实体关联及相对方向。引用可指向局部网格之外的实体。
     */
    struct OrientedEntity {
        EntityKey entity_; //!< 被引用实体。
        int orientation_{1}; //!< +1 或 -1，默认 +1。
        bool operator==(const OrientedEntity&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::Entity
     * @brief 保存分类实体的几何范围、物理归属、低维关联及可选分区信息。
     */
    struct Entity {
        EntityKey key_; //!< 实体身份。
        std::array<double, 6> bounds_{}; //!< 点使用前3值，其余实体为包围盒。
        std::vector<std::int64_t> physicalTags_; //!< 允许一个实体属于多个物理组。
        std::vector<OrientedEntity> boundary_; //!< 有序有向边界，不要求是封闭流形。
        std::vector<OrientedEntity> embedded_; //!< 嵌入实体，区别于拓扑边界。
        std::optional<EntityKey> parent_; //!< 分区实体的原始父分类，允许无父实体。
        std::vector<int> partitions_; //!< 所属分区集合。
        bool operator==(const Entity&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::Node
     * @brief 保存持久节点标签、三维位置及可选分类参数坐标。
     */
    struct Node {
        Tag tag_{}; //!< 正的持久标签，支持稀疏和大于32位的编号。
        std::array<double, 3> position_{}; //!< 三维嵌入坐标，低维网格也完整保存。
        std::optional<EntityKey> classification_; //!< 可选分类实体键。
        std::vector<double> parameters_; //!< 分类实体的参数坐标，长度0或实体维度。
        bool operator==(const Node&) const = default; //!< 值比较。
    };
    /**
     * @enum CellFamily
     * @brief 标识参考单元的拓扑族。
     * @details 结合维度、阶次与布局键识别具体节点排列。各计算模块声明其支持的布局。
     */
    enum class CellFamily {
        Point, //!< 点。
        Segment, //!< 线段。
        Triangle, //!< 三角形。
        Quadrilateral, //!< 四边形。
        Tetrahedron, //!< 四面体。
        Hexahedron, //!< 六面体。
        Prism, //!< 棱柱。
        Pyramid, //!< 棱锥。
        Polygon, //!< 多边形。
        Polyhedron, //!< 多面体。
        Trihedron, //!< 三棱面体。
        Custom //!< 自定义单元。
    };

    /**
     * @struct emberfield::mesh::ElementType
     * @brief 描述单元拓扑、阶次以及连接行的局部节点约定。
     *
     * @details family_ 表示拓扑族，dimension_ 表示参考单元维度，order_ 表示多项式阶次。
     * referenceLayout_ 将连接行映射到具体的参考节点顺序。同一拓扑族和阶次可以有多个布局。
     * 例如内置 complete 与 edge-only 布局采用各自的 Gmsh 参考节点顺序。
     * 消费连接的算法应以自身支持的布局为依据，按该顺序解释每行节点。
     *
     * nodeCount_ 为正时网格要求每行长度匹配该值。为零时网格允许变长连接，
     * 每行仍须至少含一个节点。Mesh 构造检查描述符的基本结构和连接长度，
     * 算法侧另行判断是否支持该描述符。
     *
     * @par 使用示例
     * @code{.cpp}
     * using emberfield::mesh::CellFamily;
     * using emberfield::mesh::ElementType;
     *
     * const ElementType linearTriangle{CellFamily::Triangle, 2, 3, 1, "complete"};
     * const auto localNodeCount = linearTriangle.nodeCount_;
     * @endcode
     */
    struct ElementType {
        CellFamily family_{CellFamily::Custom}; //!< 参考拓扑族。
        int dimension_{}; //!< 参考单元维度。
        std::size_t nodeCount_{}; //!< 固定节点数；0表示变长单元。
        int order_{}; //!< 多项式阶数；-1表示外部自定义或无法定义。
        std::string referenceLayout_; //!< 布局约定，如lagrange、edge-only、mini。
        bool operator==(const ElementType&) const = default; //!< 完整描述符比较。
    };

    /**
     * @struct emberfield::mesh::ElementBlock
     * @brief 保存共享布局和分类的一组单元及其压缩连接表。
     *
     * @details tags_[i] 标识块内第 i 个单元，offsets_ 中相邻两项界定该单元在 nodes_ 中的半开区间。
     * 首项为零，末项等于 nodes_ 的长度。nodes_ 的各项对应 MeshData::nodes_ 的零基索引，
     * 区间内次序由 type_ 指定。固定节点数布局要求每行等长，变长布局通过相邻偏移确定长度。
     * 空块使用单项偏移 {0}。构造 Mesh 时逐行检查非空连接与节点索引，并在所有块间检查单元标签的唯一性。
     *
     * classification_ 存在时适用于整个块，其维度与单元维度一致。物理组索引优先采用
     * physicalTags_ 中显式提供的列表，包括空列表。缺省时才从可解析的分类实体继承分组。
     *
     * @see emberfield::mesh::Mesh
     */
    struct ElementBlock {
        std::optional<EntityKey> classification_; //!< 所有单元的共同分类，可缺省。
        ElementType type_; //!< 参考拓扑和局部节点顺序约定。
        std::vector<Tag> tags_; //!< 单元持久标签。
        std::vector<Index> offsets_{0}; //!< 长度为单元数+1。
        std::vector<Index> nodes_; //!< 与各行局部节点顺序一致的零基节点索引。
        std::optional<std::vector<std::int64_t>> physicalTags_; //!< 可选块级物理标签列表，允许显式设为空列表。
        bool operator==(const ElementBlock&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::CellBoundary
     * @brief 按持久单元标签记录显式的余维一边界和相对方向。允许只记录部分边界。
     */
    struct CellBoundary {
        Tag cell_{}; //!< 上维单元标签。
        std::vector<std::pair<Tag, int>> boundary_; //!< 低一维单元的持久标签及方向 +1 或 -1。
        bool operator==(const CellBoundary&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::PhysicalGroup
     * @brief 为指定维度和标签的物理组提供可选名称。同维同名组可拥有不同标签。
     */
    struct PhysicalGroup {
        EntityKey key_; //!< 维度和正物理标签。
        std::string name_; //!< 可为空，可含空格和 UTF-8 字符。禁止 CR、LF 和 NUL。
        bool operator==(const PhysicalGroup&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::PeriodicLink
     * @brief 记录同维主从实体间的周期关系及局部节点对应。
     */
    struct PeriodicLink {
        EntityKey slave_; //!< 从实体。
        EntityKey master_; //!< 主实体，与从实体同维。
        std::vector<double> affine_; //!< 空或行主序4x4齐次仿射矩阵。
        std::vector<std::pair<Index, Index>> nodes_; //!< 从节点、主节点的零基索引对，从节点在当前映射内唯一。
        bool operator==(const PeriodicLink&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::GhostElement
     * @brief 保存幽灵单元的持久标签、拥有分区及副本分区。
     */
    struct GhostElement {
        Tag elementTag_{}; //!< 持久单元标签，可指当前局部文件外的单元。
        int owner_{}; //!< 拥有分区编号，范围为 1 到全局分区数。
        std::vector<int> replicas_; //!< 具有幽灵副本的分区编号，范围为 1 到全局分区数。
        bool operator==(const GhostElement&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::ElementPartition
     * @brief 记录当前网格某单元的普通分区与幽灵分区。两个列表共享一套分区唯一性约束。
     */
    struct ElementPartition {
        Tag elementTag_{}; //!< 当前网格中的单元持久标签。
        std::vector<int> partitions_; //!< 正常所属分区。
        std::vector<int> ghostPartitions_; //!< 该单元作为幽灵副本的分区。
        bool operator==(const ElementPartition&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::Parametrization
     * @brief 保存离散曲线或曲面的参数化样本。
     *
     * @details 曲线每个样本含三个空间坐标和参数 u。曲面每个样本含三个空间坐标、
     * 两个参数 u、v 及最大和最小曲率方向各三个分量。曲面三角划分引用该表的零基样本位置。
     */
    struct Parametrization {
        EntityKey entity_; //!< 维度1或2。
        std::vector<double> samples_; //!< 按样本连续排列的数值。
        std::vector<std::array<int, 3>> triangles_; //!< 按局部样本索引记录曲面三角形，曲线中为空。
        bool operator==(const Parametrization&) const = default; //!< 值比较。
    };

    /**
     * @struct emberfield::mesh::MeshData
     * @brief 汇集构造网格所需的可编辑宿主数据。
     *
     * @details 节点数组的顺序决定连续节点索引，元素块的顺序和各块行号决定单元位置。
     * 写入连接或周期节点映射时使用节点索引。显式单元边界、分区成员及幽灵元数据使用持久单元标签。
     * 重排节点时须同步调整所有引用连续节点索引的字段，重排元素块或行会改变已有 CellRef 的含义。
     *
     * 分类实体、物理组、周期和分区描述可按来源填写。实体几何边界按实体键记录，
     * 显式单元边界以单元标签描述。完整的结构验证发生在 Mesh 构造时。
     * 通过复制 Mesh::data() 可取得独立的编辑副本，编辑后重新构造 Mesh 以更新标签索引。
     *
     * @see emberfield::mesh::Mesh
     */
    struct MeshData {
        std::vector<Node> nodes_; //!< 节点顺序定义连续索引。
        std::vector<ElementBlock> elements_; //!< 混合单元块。
        std::vector<CellBoundary> cellBoundaries_; //!< 可选显式单元边界关联，区别于几何实体边界。
        std::vector<Entity> entities_; //!< 原始模型实体。
        std::vector<Entity> partitionedEntities_; //!< 分区后的分类实体。
        std::vector<PhysicalGroup> physicalGroups_; //!< 分组命名表。
        std::vector<PeriodicLink> periodic_; //!< 周期映射。
        std::size_t partitionCount_{}; //!< 全局分区数，0表示没有分区声明。
        std::vector<std::pair<std::int64_t, int>> ghostEntities_; //!< 幽灵实体标签及分区。
        std::vector<GhostElement> ghostElements_; //!< 幽灵单元元数据。
        std::vector<ElementPartition> elementPartitions_; //!< 独立于实体分类的单元级分区成员。
        std::vector<Parametrization> parametrizations_; //!< 离散参数化。
        bool operator==(const MeshData&) const = default; //!< 深值比较。
    };

    /**
     * @class emberfield::mesh::Mesh
     * @brief 接管宿主网格并提供经结构校验的节点标签和单元连接查询。
     *
     * @details 构造将节点的正持久标签映射到输入节点数组的位置。同一标签可以出现在不同身份空间，
     * 例如节点与单元。单元位置由块索引与块内行号描述，连接中每项直接引用节点数组。
     * 只读访问保护数据和映射的一致性，派生拓扑可借用这一稳定的编号体系。
     *
     * @par 验证边界
     * 允许空网格和混合维度，也可保存计算模块尚未支持的布局。构造检查结构、索引、标签以及关键元数据关系。
     * 几何退化、Jacobian、离散自由度和算例域适用性由后续计算和绑定流程检查。
     *
     * @par 生命周期
     * 数据和标签表由对象共同持有。复制构造产生独立的数据和索引，普通移动后来源为空。
     * 调用方在借用网格数据或连接视图期间须保证对应存储有效。编辑时复制 data()，
     * 调整连接及元数据后重新构造网格，并按需要重建依赖旧网格编号的派生数据。
     *
     * @par 使用示例
     * @code{.cpp}
     * using namespace emberfield::mesh;
     *
     * MeshData data;
     * data.nodes_ = {
     *     {42, {0.0, 0.0, 0.0}},
     *     {80, {1.0, 0.0, 0.0}},
     *     {17, {0.0, 1.0, 0.0}}
     * };
     *
     * ElementBlock surface;
     * surface.type_ = {CellFamily::Triangle, 2, 3, 1, "complete"};
     * surface.tags_ = {100};
     * surface.offsets_ = {0, 3};
     * surface.nodes_ = {0, 1, 2};
     * data.elements_.push_back(std::move(surface));
     *
     * const Mesh mesh(std::move(data));
     * const auto taggedNode = mesh.nodeIndex(42);
     * const auto& taggedPosition = mesh.data().nodes_[taggedNode].position_;
     * const auto localNodes = mesh.connectivity(0, 0);
     * const auto& firstPosition = mesh.data().nodes_[localNodes.front()].position_;
     * @endcode
     */
    class Mesh {
    public:
        /*!
         * @brief 接管并验证网格构建数据，同时建立标签查询表。
         *
         * @details 按节点顺序建立标签到索引的映射并验证节点位置和分类参数。
         * 遍历单元块检查描述符、行边界、节点索引和全局单元标签，随后以标签及维度检查显式单元边界。
         * 校验还覆盖分类实体、物理组、周期映射、分区和参数化样本。
         * 分类及实体关联检查允许保留局部网格之外的实体键。显式单元边界和单元级分区成员必须引用当前网格中的单元。
         *
         * @param[in] data 按值传入的构建数据。缺省构造空网格。
         * @throws std::invalid_argument 网格结构、数值或附属记录违反约束。
         * @throws std::bad_alloc 构建映射或校验所需的存储分配失败。
         */
        explicit Mesh(MeshData data = {});
        /*!
         * @brief 深复制网格数据及节点查询表。
         * @param[in] other 源网格。
         * @throws std::bad_alloc 分配副本存储失败。
         */
        Mesh(const Mesh& other) = default;
        /*!
         * @brief 接管网格数据及查询表，将源对象置为空网格。
         * @param[in,out] other 所有权转移来源。
         */
        Mesh(Mesh&& other) noexcept;
        /*!
         * @brief 以完整副本替换当前网格及索引。
         * @param[in] other 源网格。
         * @return 当前网格。
         * @throws std::bad_alloc 分配副本存储失败，当前对象保持原值。
         */
        Mesh& operator=(const Mesh& other);
        /*!
         * @brief 转移网格数据和索引。支持自移动，自移动保留当前值。
         * @param[in,out] other 转移来源。来源与当前对象不同时，转移后为空网格。
         * @return 当前网格。
         */
        Mesh& operator=(Mesh&& other) noexcept;

        /*!
         * @brief 借用网格拥有的构建数据。
         * @return 当前存储的只读引用。
         */
        [[nodiscard]] const MeshData& data() const noexcept { return data_; }

        /*!
         * @brief 将持久节点标签解析为网格节点位置。
         * @param[in] tag 待查询的持久节点标签。
         * @return 节点在 MeshData::nodes_ 中的零基索引。
         * @throws std::out_of_range 网格中没有该标签。
         */
        [[nodiscard]] Index nodeIndex(Tag tag) const;
        /*!
         * @brief 借用指定单元的连接行。
         *
         * @details 通过块索引与块内行号读取相邻偏移，并在扁平连接数组中取得对应子视图。
         * 各项按布局的局部节点顺序排列。
         *
         * @param[in] block 零基元素块索引。
         * @param[in] element 零基块内单元索引。
         * @return 节点连续索引的只读视图。
         * @throws std::out_of_range 元素块或单元索引越界。
         */
        [[nodiscard]] std::span<const Index> connectivity(Index block, Index element) const;

    private:
        /*!
         * @brief 同时交换网格数据与节点查询表。
         * @param[in,out] other 参与交换的另一网格。
         */
        void swap(Mesh& other) noexcept;
        MeshData data_; //!< 唯一拥有的网格值。
        std::unordered_map<Tag, Index> nodeIndices_; //!< 标签到连续节点索引的查询缓存。
    };
} // namespace emberfield::mesh
