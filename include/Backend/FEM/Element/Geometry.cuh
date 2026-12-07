/**
 * @file include/Backend/FEM/Element/Geometry.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构建一阶单纯形的米制仿射几何及活动域外侧几何。
 *
 * @details
 * 单元工厂沿空间的局部顶点顺序存储坐标和变换。侧工厂沿母单元的参考侧顺序存储侧顶点、测度与外法向。整域工厂检查相邻母单元，并把经验证的几何交给物理积分入口反复查询。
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
     * @brief 验证坐标框架和几何数值阈值。
     *
     * @details
     * 二维要求 PlanarXY，三维要求
     * SolidXYZ。坐标缩放须为有限正数，米制平面容差须有限且非负。归一化行列式阈值与法向容差均取开区间 (0, 1)，Frobenius
     * 条件数上限须有限且至少为维数。
     *
     * @par 容差的作用范围
     *
     * planarTolerance_ 按缩放后的米制坐标检查二维顶点。detTolerance_
     * 作用于无量纲量，在体单元检查归一化行列式，在侧上检查对侧顶点的法向投影。maxCondition_
     * 作用于体单元，normalTolerance_
     * 作用于侧法向及邻接检查。选项校验通过后，仍需由几何工厂按实际坐标判断各单元是否通过。
     *
     * @param[in] options 几何框架、坐标比例及验证阈值。
     * @param[in] dimension 空间维数，取 2 或 3。
     * @throws std::invalid_argument 维数、框架或阈值不合法。
     */
    void validateGeometryOptions(const GeometryOptions& options, unsigned dimension);
    class AffineCellGeometry;
    class FacetGeometry;
    class PreparedGeometry;
    /*!
     * @brief 为一个活动三角形或四面体建立米制仿射变换。
     *
     * @details
     * 沿空间行读取单元与连接。坐标乘 coordinateScale_ 转换为米。二维先检查缩放后的离面坐标，再将 z
     * 分量置零。以第一个顶点为原点，其他顶点与原点的差给出 Jacobian 的各列。局部顶点编号在整个过程中保持不变。
     *
     * @par 尺度、方向与测度
     * Core 以最长边归一化 Jacobian，对归一化矩阵做部分主元分解。检查有向行列式的绝对值和 Frobenius
     * 条件数，再恢复米制逆矩阵与行列式绝对值。负方向仍可形成有效映射。面积为行列式绝对值的一半，体积为其六分之一。
     *
     * @par 数值质量与异常定位
     *
     * 设最长边为 L，归一化矩阵为 A = J/L。奇异主元或 abs(det(A)) 不大于 detTolerance_
     * 时报告退化。逆变换先按归一化矩阵求得，再除以 L。条件数使用 A 与 A 的逆矩阵的 Frobenius
     * 范数乘积，描述映射的形状质量。物理行列式则以 abs(det(A)) 乘 L 的 D 次方恢复，其中 D
     * 为维数。即使归一化检查通过，逆变换或物理测度仍可能超出浮点表示范围。
     *
     * EvaluationError 携带原网格 CellRef。活动行可用 space.cells()[cellRow]
     * 对照该身份，进一步通过元素块和块内位置找到持久网格标签。
     *
     * @param[in] space 已构建的连续一阶空间。
     * @param[in] cellRow 从零开始的活动行。
     * @param[in] options 与空间维数相容的几何策略。
     * @return 拥有顶点、变换、测度和质量指标的几何值。
     * @throws std::invalid_argument 选项或元型不适用。
     * @throws std::out_of_range 活动行越界。
     * @throws EvaluationError 坐标越界、退化、条件数超限或几何量不可表示。
     */
    [[nodiscard]] AffineCellGeometry buildCellGeometry(const FiniteElementSpace& space, std::size_t cellRow,
                                                       const GeometryOptions& options);
    /*!
     * @brief 按指定母单元局部侧求米制几何与单位外法向。
     *
     * @details
     * 使用母单元的参考侧映射提取局部顶点。二维构造线段的垂直方向，三维由侧边向量构造法向，再借助对侧母顶点的位置确定外向。保留参考侧顶点顺序，通过调整法向符号确定方向。构建过程中核对侧测度、法向的单位长度及切向正交性。
     *
     * 单侧构建以给定母单元为参照。共享侧两边都可独立计算。是否为活动域外侧由整域拓扑的母单元使用数判定。
     *
     * @par 外向的判定
     *
     * 取从首个侧顶点指向母单元对侧顶点的向量，并用母单元最长边缩放。候选单位法向与该向量点积为正时，法向朝向母单元内部，工厂将其反号。点积绝对值小于或等于
     * detTolerance_ 时报告方向无法稳定判定。最后检查法向的长度误差，以及它与各单位侧切向量的点积绝对值。
     *
     * @param[in] space 包含该母单元的有限元空间。
     * @param[in] cell 由同一空间和选项构建的母单元几何。
     * @param[in] localSide 从零开始的母单元参考侧号。
     * @param[in] options 构建母单元几何时使用的选项。
     * @pre 调用方保证 cell 与 space 共享来源及坐标策略。
     * @return 按参考侧顺序保存的几何及迹映射。
     * @throws std::invalid_argument 选项非法、母单元缺失或维数不符。
     * @throws std::out_of_range 母单元局部侧号越界。
     * @throws EvaluationError 侧退化、外向无法确定或几何量不可表示。
     */
    [[nodiscard]] FacetGeometry buildFacetGeometry(const FiniteElementSpace& space, const AffineCellGeometry& cell,
                                                   std::size_t localSide, const GeometryOptions& options);
    /*!
     * @brief 一次性构建和验证活动域的体单元与外侧几何。
     *
     * @details
     * 先检查指针、选项和预算，再按参考元累计母侧数。共享侧的两次使用分别计数。以空间行序构建单元记录，再从原网格和活动序列生成拓扑。
     *
     * @par 共享侧验证与结果发布
     * 单个母单元使用的侧保存外侧记录。两个母单元使用的侧需来自不同母单元，并检查单位外法向之和的范数和侧测度相对差，两者均须在
     * normalTolerance_ 内。无法枚举的布局、空使用记录和超过两个使用记录的侧均会阻止发布。
     *
     * 结果共享空间并保有几何策略，适合在多个积分请求间复用。数值或邻接检查失败时只报告异常，调用方可针对对应网格单元或选项修正输入后重新准备。
     *
     * @par 索引与预算示例
     *
     * 两个共享一条边的三角形需要 2 个活动行和 6 次母侧使用，归并后才得到 5 个拓扑侧，其中 4 个为外侧。maxFacetUses
     * 应覆盖 6 次使用。topology() 中的侧索引在整张侧表中连续，外侧几何沿用该索引，因此遍历时先检查 uses_.size() 再调用
     * exteriorFacet()。
     *
     * 局部侧号由参考元定义，同一个共享侧可在两个母单元中使用不同的局部侧号。邻接检查比较两侧的外法向及以较大测度为分母的相对差。
     *
     * @param[in] space 待准备的只读空间。
     * @param[in] options 坐标框架、缩放及质量阈值。
     * @param[in] maxCells 活动行数上限。
     * @param[in] maxFacetUses 活动母单元局部侧访问数上限。
     * @return 完整只读的活动域几何。
     * @throws std::invalid_argument 指针为空、限额为零或选项非法。
     * @throws EvaluationError 超出预算，或单元质量、侧拓扑及邻居几何检查失败。
     * @see PreparedGeometry
     */
    [[nodiscard]] std::shared_ptr<const PreparedGeometry>
    buildPreparedGeometry(std::shared_ptr<const FiniteElementSpace> space, const GeometryOptions& options,
                          std::size_t maxCells = 10000000, std::size_t maxFacetUses = 40000000);
    /**
     * @class emberfield::fem::AffineCellGeometry
     * @brief 保存单个活动单纯形的仿射映射和质量检查结果。
     *
     * @details
     * 顶点沿母元局部连接顺序排列。对参考坐标 ξ，物理点由首顶点加 Jξ 得到。jacobian() 和 inverseJacobian()
     * 分别以行主序保存维数平方个条目。梯度变换需要逆矩阵的转置，积分权重使用行列式绝对值。orientation()
     * 保存局部点序对应的符号。
     *
     * 对象按值持有各数组。若将对象交给侧工厂，调用方须提供构建此值时使用的空间和几何策略。
     */
    class AffineCellGeometry {
    public:
        /*!
         * @brief 查询母单元身份。
         * @return 原网格的块索引和块内行。
         */
        [[nodiscard]] mesh::CellRef cell() const noexcept { return cell_; }

        /*!
         * @brief 查询母单元的拓扑维数。
         * @return 三角形为 2，四面体为 3。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 查询母单元顶点。
         * @return 按局部连接序排列的米制三分量坐标引用。
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& vertices() const noexcept { return vertices_; }

        /*!
         * @brief 查询从参考坐标到物理坐标的线性部分。
         * @return 行主序 D × D 矩阵的引用，各列为从首顶点出发的边向量。
         */
        [[nodiscard]] const std::vector<double>& jacobian() const noexcept { return jacobian_; }

        /*!
         * @brief 查询物理映射的逆矩阵。
         * @return 行主序 D × D 逆矩阵的引用，单位为每米。
         */
        [[nodiscard]] const std::vector<double>& inverseJacobian() const noexcept { return inverseJacobian_; }

        /*!
         * @brief 查询归一化所用的边长尺度。
         * @return 最大顶点间距，单位 m。
         */
        [[nodiscard]] double edgeScale() const noexcept { return edgeScale_; }

        /*!
         * @brief 查询归一化 Jacobian 的有向行列式。
         * @return 有符号的无量纲值。
         */
        [[nodiscard]] double normalizedDeterminant() const noexcept { return normalizedDeterminant_; }

        /*!
         * @brief 查询物理 Jacobian 的行列式绝对值。
         * @return 正值，二维单位 m²，三维单位 m³。
         */
        [[nodiscard]] double absoluteDeterminant() const noexcept { return absoluteDeterminant_; }

        /*!
         * @brief 查询单元物理测度。
         * @return 三角形面积或四面体体积。
         */
        [[nodiscard]] double measure() const noexcept { return measure_; }

        /*!
         * @brief 查询原局部编号对应的方向。
         * @return 正方向为 +1，负方向为 −1。
         */
        [[nodiscard]] int orientation() const noexcept { return orientation_; }

        /*!
         * @brief 查询仿射映射的 Frobenius 条件数。
         * @return 无量纲的条件数估计。
         */
        [[nodiscard]] double conditionEstimate() const noexcept { return conditionEstimate_; }

    private:
        AffineCellGeometry() = default; //!< 工厂候选，无公开非法状态。
        friend AffineCellGeometry buildCellGeometry(const FiniteElementSpace& space, std::size_t cellRow,
                                                    const GeometryOptions& options);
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
     * @brief 保存母单元一侧的有序顶点、迹编号、测度和单位外法向。
     *
     * @details
     * parentLocalDofs()[i] 给出第 i 个侧顶点在母单元中的局部编号。二维侧的 surfaceJacobian()
     * 为线段长度，三维侧为三角形面积的两倍，对应参考三角形的面积为
     * 1/2。侧积分以这些测度缩放参考权重，二维模型的物理厚度由调用层另外应用。
     *
     * 母元使用记录用于回查空间编号。两个相邻母单元会各有自己的局部侧次序和外向法向。
     */
    class FacetGeometry {
    public:
        /*!
         * @brief 查询母单元侧身份。
         * @return 原网格母单元引用与局部侧号。
         */
        [[nodiscard]] mesh::FacetUse use() const noexcept { return use_; }

        /*!
         * @brief 查询母单元维数。
         * @return 边的母单元为 2，三角侧的母单元为 3。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 查询侧迹编号到母单元编号的映射。
         * @return 与侧顶点同序的局部编号引用。
         */
        [[nodiscard]] const std::vector<std::size_t>& parentLocalDofs() const noexcept { return parentLocalDofs_; }

        /*!
         * @brief 查询有序侧顶点。
         * @return 沿母单元参考侧顺序保存的米制坐标引用。
         */
        [[nodiscard]] const std::vector<std::array<double, 3>>& vertices() const noexcept { return vertices_; }

        /*!
         * @brief 查询相对于母单元的外法向。
         * @return 三个分量的单位向量引用，二维 z 分量为零。
         */
        [[nodiscard]] const std::array<double, 3>& normal() const noexcept { return normal_; }

        /*!
         * @brief 查询参考侧到物理侧的测度缩放。
         * @return 二维为边长，三维为三角侧面积的两倍。
         */
        [[nodiscard]] double surfaceJacobian() const noexcept { return surfaceJacobian_; }

        /*!
         * @brief 查询物理侧测度。
         * @return 二维为长度，三维为面积。
         */
        [[nodiscard]] double measure() const noexcept { return measure_; }

    private:
        FacetGeometry() = default; //!< 仅工厂候选。
        friend FacetGeometry buildFacetGeometry(const FiniteElementSpace& space, const AffineCellGeometry& cell,
                                                std::size_t localSide,
                                                const GeometryOptions& options);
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
     * @brief 共享有限元空间并持有可复用的活动域几何。
     *
     * @details
     * cells() 沿活动行排列，topology()
     * 以规范节点键确定侧索引。两种索引各有用途，积分入口按活动行查询体单元，按拓扑侧索引查询外侧。内部侧用于邻接验证，外侧表仅在单个母单元使用的侧位置存储数值几何。
     *
     * 对象拥有几何及选项并共享原空间。只读引用随对象有效。积分结果各自拥有数值数组并保留空间来源，可在几何对象释放后继续读取。坐标比例、空间或活动域改变后应重新准备。
     *
     * @par 几何与积分的复用边界
     *
     * 准备对象缓存每个母单元的常量仿射变换和外侧数据。使用不同求积精度时可共享此对象，积分入口会按所选规则分别生成自己的点、权重及基函数表。借用的侧几何引用适合立即取测度或法向，需要跨对象生命周期使用时可保存数值副本。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * double totalExteriorMeasure(std::shared_ptr<const emberfield::fem::FiniteElementSpace> space,
     *                             const emberfield::fem::GeometryOptions& options) {
     *     const auto geometry = emberfield::fem::buildPreparedGeometry(space, options);
     *     double measure = 0.0;
     *     const auto& facets = geometry->topology().facets_;
     *     for (std::size_t index = 0; index < facets.size(); ++index) {
     *         if (facets[index].uses_.size() == 1) {
     *             measure += geometry->exteriorFacet(index).measure();
     *         }
     *     }
     *     return measure;
     * }
     * @endcode
     */
    class PreparedGeometry {
    public:
        /*!
         * @brief 查询几何所用的有限元空间。
         * @return 共享只读空间的指针引用。
         */
        [[nodiscard]] const std::shared_ptr<const FiniteElementSpace>& space() const noexcept { return space_; }

        /*!
         * @brief 查询构建时采用的几何策略。
         * @return 当前对象持有的选项副本的引用。
         */
        [[nodiscard]] const GeometryOptions& options() const noexcept { return options_; }

        /*!
         * @brief 查询活动行对应的单元几何。
         * @return 与 space()->cells() 同序的只读数组引用。
         */
        [[nodiscard]] const std::vector<AffineCellGeometry>& cells() const noexcept { return cells_; }

        /*!
         * @brief 查询几何所用的活动侧拓扑。
         * @return 为 exteriorFacet() 提供侧编号的只读引用。
         */
        [[nodiscard]] const mesh::FacetTopology& topology() const noexcept { return *topology_; }

        /*!
         * @brief 借用拓扑指定位置的外侧几何。
         * @param[in] index 从零开始的拓扑侧索引。
         * @return 随准备对象有效的只读几何引用。
         * @throws std::out_of_range 拓扑侧索引越界。
         * @throws std::invalid_argument 该索引对应内部侧。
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
