/**
 * @file include/Backend/FEM/Space/Space.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构建连续一阶有限元空间及网格与自由度之间的编号映射。
 *
 * @details
 * 空间构建器检查活动单元和参考元键，管理局部连接工作区与不可变结果。几何求值、迹自由度查询和符号组装借用同一套活动行与全局编号。
 */
#pragma once
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <memory>

namespace emberfield::fem {
    using DofIndex = std::uint64_t; //!< 空间内编号；不等于节点索引或GPU矩阵int索引。
    /**
     * @enum DofKind
     * @brief 自由度来源；当前只构造顶点取值。
     */
    enum class DofKind {
        Vertex //!< 网格顶点上的自由度。
    };

    /**
     * @struct emberfield::fem::DofInfo
     * @brief 保存全局自由度在参考元和网格上的来源。
     *
     * @details
     * 当前空间为每个活动顶点建立一个标量自由度，node_
     * 总是保存零基网格节点索引。持久节点标签可在原网格对应节点记录中读取。
     */
    struct DofInfo {
        DofKind kind_{DofKind::Vertex}; //!< 来源类别。
        std::optional<mesh::Index> node_; //!< 可选Mesh节点位置；当前Vertex始终有值。
    };
    /**
     * @enum SpaceIssueCode
     * @brief 空间构建问题的稳定代码，独立于物理算例和JSON路径。
     */
    enum class SpaceIssueCode {
        NullMesh, //!< 缺少网格。
        EmptyActive, //!< 活动单元集合为空。
        LengthMismatch, //!< 相关数组长度不一致。
        CellOutOfRange, //!< 单元索引越界。
        DuplicateCell, //!< 同一单元重复选择。
        DuplicateConnectivity, //!< 多个单元具有重复连接关系。
        RepeatedNode, //!< 一个单元重复引用同一节点。
        DimensionMismatch, //!< 活动单元维数不一致。
        UnsupportedElement, //!< 不支持该单元类型。
        IncompatibleGeometry, //!< 几何对象与空间来源不相容。
        ResourceLimit, //!< 超过资源限制。
        IndexOverflow, //!< 索引转换溢出。
        UnappliedRelations //!< 存在尚未应用的网格关系。
    };

    /**
     * @struct emberfield::fem::SpaceIssue
     * @brief 记录编号警告或错误，并在可定位时附上原网格单元与局部位置。
     *
     * @details
     * cell_ 使用原网格的块号和块内行，localDof_ 使用单元局部顺序。例如重复节点可同时携带母单元及重复位置。
     */
    struct SpaceIssue {
        SpaceIssueCode code_{SpaceIssueCode::EmptyActive}; //!< 稳定问题代码。
        bool error_{true}; //!< 错误阻止发布；警告只说明能力边界。
        std::optional<mesh::CellRef> cell_; //!< 相关活动单元，允许为空。
        std::optional<std::size_t> localDof_; //!< 可确定时的局部自由度号。
        std::string message_; //!< 中文解释，不作为机器错误码使用。
    };

    /**
     * @struct emberfield::fem::SpaceLimits
     * @brief 分别限制活动行、局部展开、全局编号和诊断条数。
     *
     * @details
     * 两个三角形共边时，共有六个局部顶点访问和四个唯一全局自由度，分别计入 maxLocalDofs_ 和
     * maxGlobalDofs_。诊断达到上限后保留错误和截断状态。
     */
    struct SpaceLimits {
        std::size_t maxCells_{1000000}; //!< 活动单元上限。
        std::size_t maxLocalDofs_{4000000}; //!< 局部DOF总数上限。
        std::size_t maxGlobalDofs_{4000000}; //!< 全局DOF数上限。
        std::size_t maxDiagnostics_{100}; //!< 保存诊断条数，截断不丢错误状态。
    };
    class FiniteElementSpace;

    /**
     * @struct emberfield::fem::SpaceBuildResult
     * @brief 保存最终空间和限长构建诊断。
     *
     * @details
     * 只有无错误时发布只读空间。周期或分区关系未被应用时，可以同时返回局部空间与警告。hasErrors_
     * 汇总本次收到的所有错误，truncated_
     * 表示有诊断未保存。调用方可以独立检查报告，对于必须处理周期或分布式关系的场景应由上层决定是否采用结果。
     */
    struct SpaceBuildResult {
        std::shared_ptr<const FiniteElementSpace> space_; //!< 成功发布的只读空间。
        std::vector<SpaceIssue> issues_; //!< 限长诊断数组。
        bool hasErrors_{}; //!< 包括被截断条目的错误状态。
        bool truncated_{}; //!< 是否有诊断未保留。
    };

    /**
     * @class emberfield::fem::FiniteElementSpace
     * @brief 共享活动网格并拥有连续 P1 标量空间的映射表。
     *
     * @details
     * 二维使用完整 Triangle3，三维使用完整
     * Tet4，同一实例中的活动单元维数一致。按原网格的连续节点索引升序对参与的顶点编号。同一节点被多个单元引用时，共享一个全局自由度。坐标重合的不同节点仍分别编号。
     *
     * @par 活动行、局部号和全局号
     * cells() 保持构建时的活动行序。cellDofs(e) 按母单元原有连接次序返回局部顶点到全局自由度的映射。cellPosition()
     * 用原网格 CellRef 查询活动行，nodeDof() 接收原网格中的零基节点索引，dofInfo()
     * 可以从全局自由度反查节点。活动行交换会改变逐单元数组次序，而同一顶点集合的全局编号依然按节点索引确定。
     *
     * @par 所有权与下游复用
     * 空间保存网格的共享所有权及活动序列和元型键的副本。查询返回的引用或 span
     * 应在对应对象有效期内使用。边界迹由母单元局部侧顺序提取，后续可用同一编号准备约束和符号组装。周期、幽灵和分区关系由上层显式处理。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::vector<emberfield::fem::DofIndex> firstActiveCellDofs(
     *     std::shared_ptr<const emberfield::mesh::Mesh> mesh,
     *     std::span<const emberfield::mesh::CellRef> active,
     *     std::span<const emberfield::fem::ElementKey> keys) {
     *     using namespace emberfield::fem;
     *     const auto built = buildFiniteElementSpace(mesh, active, keys);
     *     if (!built.space_) {
     *         return {};
     *     }
     *
     *     const auto row = built.space_->cellPosition(active.front());
     *     if (!row) {
     *         return {};
     *     }
     *
     *     const auto dofs = built.space_->cellDofs(*row);
     *     return {dofs.begin(), dofs.end()};
     * }
     * @endcode
     */
    class FiniteElementSpace {
    public:
        /*!
         * @brief 查询活动参考单元的共同拓扑维数。
         * @return 二维三角形空间为 2，三维四面体空间为 3。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 查询空间纳入的活动单元数。
         * @return 活动行数。
         */
        [[nodiscard]] std::size_t cellCount() const noexcept { return cells_.size(); }

        /*!
         * @brief 查询全局连续标量自由度总数。
         * @return 活动顶点去重后得到的全局向量长度。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofInfo_.size(); }

        /*!
         * @brief 借用构建空间所用的网格。
         * @return 原共享网格的只读引用。
         */
        [[nodiscard]] const mesh::Mesh& mesh() const noexcept { return *mesh_; }

        /*!
         * @brief 借用原网格单元引用序列。
         * @return 按活动输入顺序保存的视图，随空间对象有效。
         */
        [[nodiscard]] std::span<const mesh::CellRef> cells() const noexcept { return cells_; }

        /*!
         * @brief 查询活动行的局部到全局编号。
         * @param[in] cell 零基活动行号，范围为 [0, cellCount())。
         * @return 按母单元连接顺序排列的只读视图，随空间对象有效。
         * @throws std::out_of_range 活动行越界。
         */
        [[nodiscard]] std::span<const DofIndex> cellDofs(std::size_t cell) const;
        /*!
         * @brief 按网格单元身份二分定位活动行。
         * @param[in] cell 原网格的块索引和块内行。
         * @return 对应的零基活动行。查无该单元时为空。
         */
        [[nodiscard]] std::optional<std::size_t> cellPosition(mesh::CellRef cell) const noexcept;

        /*!
         * @brief 查询活动单元的元型、基函数族和阶次。
         * @param[in] cell 零基活动行号。
         * @return 该行的参考元目录键。
         * @throws std::out_of_range 活动行越界。
         */
        [[nodiscard]] ElementKey elementKey(std::size_t cell) const { return elementKeys_.at(cell); }

        /*!
         * @brief 按全局编号查询自由度来源。
         * @param[in] dof 零基全局自由度编号。
         * @return 源信息的只读引用，随空间对象有效。
         * @throws std::out_of_range 全局编号越界。
         */
        [[nodiscard]] const DofInfo& dofInfo(DofIndex dof) const;
        /*!
         * @brief 查询网格节点在空间中的全局自由度。
         * @param[in] node 原网格节点的零基数组索引。
         * @return 对应自由度。有效节点未参与活动空间时为空。
         * @throws std::out_of_range 原网格节点索引越界。
         */
        [[nodiscard]] std::optional<DofIndex> nodeDof(mesh::Index node) const;

    private:
        /*!
         * @brief 为构建器创建尚待填充的空间候选。
         */
        FiniteElementSpace() = default;
        friend SpaceBuildResult buildFiniteElementSpace(std::shared_ptr<const mesh::Mesh> mesh,
                                                        std::span<const mesh::CellRef> active,
                                                        std::span<const ElementKey> elements, SpaceLimits limits);
        std::shared_ptr<const mesh::Mesh> mesh_; //!< 网格共享只读所有权。
        unsigned dimension_{}; //!< 活动域维数。
        std::vector<mesh::CellRef> cells_; //!< 调用者的活动单元顺序。
        std::vector<ElementKey> elementKeys_; //!< 与cells等长的有限元键。
        std::vector<std::size_t> cellOffsets_; //!< 局部DOF行边界，长度E+1。
        std::vector<DofIndex> cellDofs_; //!< 连续局部到全局映射。
        std::vector<DofInfo> dofInfo_; //!< 按活动节点Index升序的来源。
        std::vector<std::pair<mesh::CellRef, std::size_t>> cellLookup_; //!< 按CellRef排序的空间行查询。
    };

    /*!
     * @brief 将诊断枚举转换为稳定的静态字符串。
     * @param[in] code 空间问题代码。
     * @return 诊断名称。未知枚举对应 SPACE_UNKNOWN。
     */
    [[nodiscard]] const char* spaceIssueName(SpaceIssueCode code) noexcept;
    /*!
     * @brief 为活动单元构造连续一阶标量有限元空间。
     *
     * @details
     * 先检查网格、活动表与元型键数组的关联及资源上限。逐行验证单元引用、统一维数和完整一阶几何布局。构建器分别检查重复
     * CellRef、单元内重复节点以及不同单元引用相同完整节点集合的情况。顶点连接按原顺序记录，拓扑重复判定使用节点身份。
     *
     * @par 编号与查找表
     * 按节点索引排序去重后产生全局自由度，验证唯一编号规模。局部编号表沿每个单元原连接顺序填充，活动行保留输入次序。另建按
     * CellRef 排序的辅助查找表，便于原网格单元身份反查活动行。
     *
     * @par 诊断和发布
     * 异常的网格输入、预算超限或元型错配进入结果诊断。周期或分区关系存在时报告 UnappliedRelations
     * 警告，空间仍按本地连接构建。保留错误标志独立于诊断容量，只有全部必要检查通过才移入共享空间。后续物理入口可以对该空间执行自己的适用性检查。
     *
     * @param[in] mesh 非空网格的共享所有权。空指针形成诊断。
     * @param[in] active 非空活动单元引用数组，顺序成为空间行序。
     * @param[in] elements 与 active 逐行对应的连续 Lagrange P1 元型键。
     * @param[in] limits 活动行、局部和全局自由度及诊断上限。
     * @return 空间或失败报告。成功时也可能附有未应用网格关系的警告。
     * @throws std::invalid_argument 任一限额为零。
     */
    [[nodiscard]] SpaceBuildResult buildFiniteElementSpace(std::shared_ptr<const mesh::Mesh> mesh,
                                                           std::span<const mesh::CellRef> active,
                                                           std::span<const ElementKey> elements,
                                                           SpaceLimits limits = {});
    /*!
     * @brief 沿母单元参考侧顺序取得迹自由度的全局编号。
     *
     * @details
     * 先用 FacetUse::cell_ 查找活动行，再通过该行元型和局部侧号取得参考侧上的母元局部自由度表。按表从 cellDofs()
     * 收集全局编号，原顺序可直接用于组装侧载荷或局部矩阵。网格拓扑侧键采用排序后的节点身份，而迹序由此处的母元侧规则确定。一个共享侧可从两个不同的
     * FacetUse 分别查询。
     *
     * @param[in] space 含该母单元的有限元空间。
     * @param[in] use 原网格母单元引用和零基局部侧号。
     * @return 独立拥有的迹自由度数组，保留参考侧顺序。
     * @throws std::out_of_range 母单元未参与空间或局部侧编号越界。
     */
    [[nodiscard]] std::vector<DofIndex> facetDofs(const FiniteElementSpace& space, mesh::FacetUse use);
} // namespace emberfield::fem
