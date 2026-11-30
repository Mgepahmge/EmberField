/**
 * @file include/Backend/FEM/Element/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 建立并查询一阶单纯形单元和外侧仿射几何。
 *
 * @details 从有限元空间与网格读取按局部编号排列的顶点，交给 Core 计算
 * Jacobian、物理梯度及外向法向。几何准备还核对共享侧一致性和侧访问预算， 再发布只读结果。
 *
 * 局部几何对象保留母元、维数、尺度和测度信息。批量积分用共享准备对象查询对应行，保证几何与自由度顺序一致。
 */
/**
 * @namespace emberfield::fem::detail
 * @brief 受限几何构造与共享拓扑访问。
 */

#pragma once
#include <Backend/FEM/Space/Space.cuh>
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <Core/DataStructure/FEM/Geometry.cuh>

namespace emberfield::fem {
    namespace detail {
        class GeometryAccess;
    }
    /*!
     * @brief 校验数值策略。
     * @param[in] options 选项。
     * @param[in] dimension 空间维数。
     * @pre 无。
     * @note 无返回值；非法选项抛invalid_argument。
     * @code{.cpp}
     * validateGeometryOptions(o, 2);
     * @endcode
     */
    void validateGeometryOptions(const GeometryOptions& options, unsigned dimension);
    class AffineCellGeometry;
    class FacetGeometry;
    class PreparedGeometry;
    /*!
     * @brief 计算一个活动单元的仿射几何。
     *
     * @details
     * 根据活动行读取参考布局和连接，将与单元对应的局部顶点按原编号交给 Core。计算使用尺度归一化来估计
     * Jacobian、方向和病态程度，再生成物理坐标、 逆变换及测度。
     *
     * 结果由调用方持有并保留母元身份。几何不能表示、退化或不符合尺度和条件门槛时，通过带单元位置的 EvaluationError
     * 报告。
     * @param[in] space 空间。
     * @param[in] cellRow 活动行。
     * @param[in] options 几何策略。
     * @pre 空间不可经别名修改。
     * @return 拥有米制几何的值。
     * @throws std::invalid_argument 策略错误；out_of_range行错误；EvaluationError数值/几何失败。
     *
     * @code{.cpp}
     * auto g = buildCellGeometry(space, 0, o);
     * @endcode
     */
    [[nodiscard]] AffineCellGeometry buildCellGeometry(const FiniteElementSpace& space, std::size_t cellRow,
                                                       const GeometryOptions& options);
    /*!
     * @brief 构造给定母元局部侧的物理几何。
     *
     * @details
     * 按参考元素的迹映射选择母元顶点，计算该侧的物理测度与
     * Jacobian，并比较侧与母元位置以确定外向单位法向。返回值保留母元引用及局部迹自由度顺序， 供自然积分和侧关联匹配。
     *
     * 母元和空间必须属于同一活动域。退化侧、非法局部号和无法表示的测度按几何检查报告。
     * @param[in] space 空间。
     * @param[in] cell 母单元几何。
     * @param[in] localSide 局部侧。
     * @param[in] options 原几何策略。
     * @pre cell必须来自相同space与options。
     * @return 有序侧几何；非法参数/越界抛标准异常，数值失败抛EvaluationError。
     *
     * @code{.cpp}
     * auto f = buildFacetGeometry(space, g, 1, o);
     * @endcode
     */
    [[nodiscard]] FacetGeometry buildFacetGeometry(const FiniteElementSpace& space, const AffineCellGeometry& cell,
                                                   std::size_t localSide, const GeometryOptions& options);
    /*!
     * @brief 事务性准备活动域几何。
     *
     * @details
     * 先核对空间、选项和预算，并预检所有活动单元的侧访问总数。构造逐单元几何及活动域侧拓扑后，单侧使用的面作为外侧保存，双侧使用的面检查两母单元的法向和侧测度是否相容。
     *
     * 返回的几何对象共享有限元空间，并一次性固定该空间所需的单元和外侧几何表。调用者可从同一对象取得积分所需的几何，无需为每个算子重建拓扑。
     *
     * @throws std::invalid_argument 空间为空、限额为零或选项非法。
     * @throws EvaluationError 超出准备限额，或单元、侧拓扑及邻居的几何不相容。
     *
     * @param[in] space 共享空间。
     * @param[in] options 坐标策略。
     * @param[in] maxCells 单元上限。
     * @param[in] maxFacetUses 侧use上限。
     * @pre 正限额且空间不变。
     * @return 完整不可变几何；首个几何失败抛EvaluationError，无半成功对象。
     * @code{.cpp}
     * auto g = buildPreparedGeometry(space, o);
     * @endcode
     */
    [[nodiscard]] std::shared_ptr<const PreparedGeometry>
    buildPreparedGeometry(std::shared_ptr<const FiniteElementSpace> space, const GeometryOptions& options,
                          std::size_t maxCells = 10000000, std::size_t maxFacetUses = 40000000);
    /**
     * @class emberfield::fem::AffineCellGeometry
     * @brief 一个活动单纯形的已验证仿射映射，负方向不改变局部节点序。
     * @code{.cpp}
     * auto g = buildCellGeometry(space, 0, o);
     * auto v = g.measure();
     * @endcode
     */
    class AffineCellGeometry {
    public:
        /*!
         * @brief 母单元身份；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.cell();
         * @endcode
         */
        [[nodiscard]] mesh::CellRef cell() const noexcept { return cell_; }

        /*!
         * @brief 维数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dimension();
         * @endcode
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 米制有序顶点；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.vertices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& vertices() const noexcept { return vertices_; }

        /*!
         * @brief 行主序J；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.jacobian();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& jacobian() const noexcept { return jacobian_; }

        /*!
         * @brief 行主序J逆；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.inverseJacobian();
         * @endcode
         */
        [[nodiscard]] const std::vector<double>& inverseJacobian() const noexcept { return inverseJacobian_; }

        /*!
         * @brief 最大边长；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.edgeScale();
         * @endcode
         */
        [[nodiscard]] double edgeScale() const noexcept { return edgeScale_; }

        /*!
         * @brief 归一化有向行列式；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.normalizedDeterminant();
         * @endcode
         */
        [[nodiscard]] double normalizedDeterminant() const noexcept { return normalizedDeterminant_; }

        /*!
         * @brief 物理行列式绝对值；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.absoluteDeterminant();
         * @endcode
         */
        [[nodiscard]] double absoluteDeterminant() const noexcept { return absoluteDeterminant_; }

        /*!
         * @brief 面积或体积；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.measure();
         * @endcode
         */
        [[nodiscard]] double measure() const noexcept { return measure_; }

        /*!
         * @brief 映射符号；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.orientation();
         * @endcode
         */
        [[nodiscard]] int orientation() const noexcept { return orientation_; }

        /*!
         * @brief Frobenius条件数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.conditionEstimate();
         * @endcode
         */
        [[nodiscard]] double conditionEstimate() const noexcept { return conditionEstimate_; }

    private:
        AffineCellGeometry() = default; //!< 工厂候选，无公开非法状态。
        friend AffineCellGeometry buildCellGeometry(const FiniteElementSpace&, std::size_t, const GeometryOptions&);
        mesh::CellRef cell_; //!< 母单元身份。
        unsigned dimension_{}; //!< 维数。
        std::vector<std::array<double, 3>> vertices_; //!< 原顺序的米制顶点。
        std::vector<double> jacobian_; //!< 行主序J。
        std::vector<double> inverseJacobian_; //!< 行主序J逆。
        double edgeScale_{}; //!< 最大边长。
        double normalizedDeterminant_{}; //!< det(J/L)。
        double absoluteDeterminant_{}; //!< |det J|。
        double measure_{}; //!< 面积或体积。
        int orientation_{}; //!< +1或-1。
        double conditionEstimate_{}; //!< Frobenius条件数。
    };
    /**
     * @class emberfield::fem::FacetGeometry
     * @brief 按母元侧序保存正测度和外法向，不携带物理厚度。
     * @code{.cpp}
     * auto f = buildFacetGeometry(space, cell, 0, o);
     * @endcode
     */
    class FacetGeometry {
    public:
        /*!
         * @brief 母元局部侧；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.use();
         * @endcode
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 母单元维数；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.dimension();
         * @endcode
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 迹到母局部映射；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.parentLocalDofs();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 有序米制侧顶点；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.vertices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& vertices() const noexcept { return vertices_; }

        /*!
         * @brief 单位外法向；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.normal();
         * @endcode
         */
        [[nodiscard]] const std::array<double, 3>& normal() const noexcept { return normal_; }

        /*!
         * @brief 侧Jacobian测度；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.surfaceJacobian();
         * @endcode
         */
        [[nodiscard]] double surfaceJacobian() const noexcept { return surfaceJacobian_; }

        /*!
         * @brief 长度或面积；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.measure();
         * @endcode
         */
        [[nodiscard]] double measure() const noexcept { return measure_; }

    private:
        FacetGeometry() = default; //!< 仅工厂候选。
        friend FacetGeometry buildFacetGeometry(const FiniteElementSpace&, const AffineCellGeometry&, std::size_t,
                                                const GeometryOptions&);
        mesh::FacetUse use_; //!< 母元局部侧。
        unsigned dimension_{}; //!< 母元维数。
        std::vector<std::size_t> parentLocalDofs_; //!< 有序迹到母局部映射。
        std::vector<std::array<double, 3>> vertices_; //!< 有序侧顶点。
        std::array<double, 3> normal_{}; //!< 外法向。
        double surfaceJacobian_{}; //!< 参考侧到物理侧测度比。
        double measure_{}; //!< 长度或面积。
    };
    /**
     * @class emberfield::fem::PreparedGeometry
     * @brief 共享空间及其体单元、活动拓扑和外侧几何。
     *
     * @details
     * 候选在保存活动单元的仿射几何后，按拓扑检查关联。不支持单元、非流形侧或共享侧法向和测度不相容会阻止发布。外侧几何与拓扑索引对齐，内部侧只用于一致性检查。
     *
     * 对象持有空间、拓扑和数值数组，供多个积分表安全使用。几何容差和输入比例只在构建期生效。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto geometry = buildPreparedGeometry(space, options);
     * const auto table = evaluateCellIntegration(geometry, 0, 2);
     * @endcode
     */
    class PreparedGeometry {
    public:
        /*!
         * @brief 共享空间；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.space();
         * @endcode
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 几何策略快照；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.options();
         * @endcode
         */
        [[nodiscard]] const GeometryOptions& options() const noexcept { return options_; }

        /*!
         * @brief 按空间行的单元记录；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.cells();
         * @endcode
         */
        [[nodiscard]] const std::vector<AffineCellGeometry>& cells() const noexcept { return cells_; }

        /*!
         * @brief 独立侧拓扑；无参数无额外前提。
         *
         * @return 只读值或借用引用。
         *
         * @code{.cpp}
         * auto value = obj.topology();
         * @endcode
         */
        [[nodiscard]] const mesh::FacetTopology& topology() const noexcept { return *topology_; }

        /*!
         * @brief 查询一个外侧。
         *
         * @param[in] index 拓扑侧行。
         *
         * @pre 无。
         * @return 只读侧记录；越界out_of_range，内部侧invalid_argument。
         * @code{.cpp}
         * auto& side = p.exteriorFacet(i);
         * @endcode
         */
        [[nodiscard]] const FacetGeometry& exteriorFacet(std::size_t index) const;

    private:
        PreparedGeometry() = default; //!< 仅工厂候选。
        friend class detail::GeometryAccess; //!< 内部工厂可共享经同源核查的拓扑。
        std::shared_ptr<const FiniteElementSpace> space_; //!< 不可变空间所有权。
        GeometryOptions options_; //!< 统一策略。
        std::vector<AffineCellGeometry> cells_; //!< 活动行几何。
        std::shared_ptr<const mesh::FacetTopology> topology_; //!< 独立工厂拥有或内部同源共享的只读拓扑。
        std::vector<std::optional<FacetGeometry>> exterior_; //!< 仅外侧槽有记录。
    };
} // namespace emberfield::fem
