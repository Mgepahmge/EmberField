/**
 * @file include/Core/Algorithms/FEM/SimplexLocation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造单纯形包围盒树并按容差定位查询点。
 *
 * @details
 * 树按最长坐标跨度二分，叶节点保存活动行顺序区间。查询在候选单纯形闭包上计算最近点及重心权重，多单元有效时取行号最小者，供点监测稳定复用。
 */
#pragma once
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace emberfield::algorithms::fem {
    /// 借用按原局部顺序排列的三个或四个米制顶点。
    using SimplexVertices = std::span<const std::array<double, 3>>;
    /*!
     * @brief 给点定位的米制容差加上随坐标量级变化的舍入余量。
     * @details 取三个坐标分量绝对值与一的最大值，将其乘以 64 倍 double 机器精度后加到输入容差。
     * 该值可同时用于包围盒扩张和单纯形闭包距离检查。
     * @param[in] point 有限的米制三维坐标。
     * @param[in] tolerance 非负且有限的用户距离容差，单位 m。
     * @return 用于查询的有效距离容差，单位 m。
     * @throws std::invalid_argument 有效容差非有限。
     * @code{.cpp}
     * const auto effective = simplexLocationTolerance(point, tolerance);
     * @endcode
     */
    double simplexLocationTolerance(const std::array<double, 3>& point, double tolerance);
    /*!
     * @brief 将重心权重映射回米制物理坐标。
     * @details 按原始顶点顺序累加各坐标分量，支持三角形和四面体。调用方提供与顶点同序的有效权重。
     * 三角形只读取前三项。定位过程与监测输出使用相同的累加顺序。
     * @param[in] vertices 局部顺序上的三或四个顶点。
     * @param[in] weights 同一单纯形的重心权重。
     * @return 三分量物理坐标。
     * @code{.cpp}
     * const auto actual = interpolateSimplexPoint(cells[row], weights);
     * @endcode
     */
    std::array<double, 3> interpolateSimplexPoint(SimplexVertices vertices, const std::array<double, 4>& weights);

    /**
     * @struct emberfield::algorithms::fem::SimplexBox
     * @brief 描述包围盒树的一个节点及其候选行段。
     *
     * @details low_ 与 high_ 是米制三维坐标中各轴的最小值和最大值。first_ 与 end_
     * 界定最终行排列中的半开区间。内部节点的左右子节点分别覆盖该区间的两个子段。
     * 叶节点以 size_t 的最大值表示无子节点。节点只保存索引和几何范围，
     * 查询时还须借用建树所用的顶点序列和最终行排列。
     *
     * @see emberfield::algorithms::fem::buildSimplexTree
     * @see emberfield::algorithms::fem::locateSimplex
     */
    struct SimplexBox {
        std::array<double, 3> low_{}, //!< 空间包围盒的低端点。
            high_{}; //!< 空间包围盒的高端点。
        std::size_t first_{}, //!< 节点覆盖区间的起始位置。
            end_{}, //!< 节点覆盖区间的结束位置。
            left_{std::numeric_limits<std::size_t>::max()}, //!< 左子节点编号，空时为
                                                            //!< std::numeric_limits<std::size_t>::max()。
            right_{std::numeric_limits<std::size_t>::max()}; //!< 右子节点编号，空时为
                                                             //!< std::numeric_limits<std::size_t>::max()。
    };

    /*!
     * @brief 为三角形或四面体候选行建立轴对齐包围盒树。
     *
     * @details 逐行遍历当前区间的顶点，计算三个方向的坐标范围，再将节点追加到 boxes。
     * 当区间超过八行时，沿跨度最大的坐标轴按各单元顶点坐标和做中位划分。
     * 坐标和相同则使用原行号比较。划分改写 order 的对应区间，两个子段递归构建，
     * 并将子节点在 boxes 中的数组下标写回父节点。
     *
     * @par 根节点与存储
     * 根节点下标等于调用前 boxes 的长度。节点存储的是数组下标，允许追加时发生重分配。
     * cells 的原行序保持有效，查询时用最终 order 从叶段位置找回原行。
     * 设候选数为 m，节点数为 O(m)。每一树层的包围范围共扫描 O(m) 个候选，
     * 中位划分使树深为 O(log(m+1))。
     *
     * @param[in] cells 按原活动行保存的米制单纯形顶点视图。
     * @param[in,out] order 有效活动行号排列，当前区间会被重排。
     * @param[in,out] boxes 追加树节点的宿主容器。
     * @param[in] first 当前区间起点，包含该位置。
     * @param[in] end 当前区间终点，不包含该位置。
     * @pre 区间非空且在 order 范围内，行号和单纯形顶点均有效。
     * @throws std::bad_alloc 追加节点时分配失败。此时可能已经追加部分节点或重排部分行。
     * @see emberfield::algorithms::fem::locateSimplex
     */
    void buildSimplexTree(std::span<const SimplexVertices> cells, std::vector<std::size_t>& order,
                          std::vector<SimplexBox>& boxes, std::size_t first, std::size_t end);
    /*!
     * @brief 在容差范围内选取原活动行号最小的单纯形并保存对应重心权重。
     *
     * @details 对每个树节点将轴对齐包围盒按容差扩张，查询点落在扩张盒外时剪去整个子树。
     * 到达叶节点后，跳过原行号不小于当前最佳行号的候选。其余候选枚举顶点非空子集，
     * 在每个子集张成的仿射空间上求投影，舍弃奇异子问题及含负值或非有限值的重心表示。
     * 从有效投影中选择闭包内的最近点，再比较该点到查询点的欧氏距离与容差。
     *
     * @par 选取规则与输出
     * 任一单元内部用最短距离确定重心权重。多个单元都满足距离容差时，则用原行号选择单元。
     * 因此共享边、面或顶点上的定位不依赖树遍历顺序。选中后同时更新 row 和 weights。
     * 三角形使用前三个重心分量，余项为零。对于固定维数，每个候选最多检查 15 个非空子集，
     * 树剪枝失效时可能检查全部候选。
     *
     * @param[in] cells 建树时原行顺序下的三角形或四面体顶点视图。
     * @param[in] order 建树完成后的行排列。
     * @param[in] boxes 建树得到的有效节点数组。
     * @param[in] index 开始搜索的节点下标。
     * @param[in] point 有限米制查询点。
     * @param[in] tolerance 有限非负的米制距离容差。
     * @param[in,out] row 已知的最佳原行号。首次搜索用 size_t 的最大值。
     * @param[in,out] weights 与当前最佳行对应的局部重心权重。
     * @pre 节点、行排列和顶点来自同一次构建，且候选单纯形非退化。
     * @note 未找到更小的有效行时，row 与 weights 保留传入值。
     * @see emberfield::algorithms::fem::simplexLocationTolerance
     *
     * @code{.cpp}
     * // order 已填入候选原行号，cells 保存非退化单纯形。
     * std::vector<SimplexBox> boxes;
     * if (!order.empty()) {
     *     buildSimplexTree(cells, order, boxes, 0, order.size());
     *     auto row = std::numeric_limits<std::size_t>::max();
     *     std::array<double, 4> weights{};
     *     const auto tolerance = simplexLocationTolerance(point, requestedTolerance);
     *     locateSimplex(cells, order, boxes, 0, point, tolerance, row, weights);
     *     if (row != std::numeric_limits<std::size_t>::max()) {
     *         const auto actualPoint = interpolateSimplexPoint(cells[row], weights);
     *         // actualPoint 与 weights 可供点监测复用。
     *     }
     * }
     * @endcode
     */
    void locateSimplex(std::span<const SimplexVertices> cells, std::span<const std::size_t> order,
                       std::span<const SimplexBox> boxes, std::size_t index, const std::array<double, 3>& point,
                       double tolerance, std::size_t& row, std::array<double, 4>& weights);
} // namespace emberfield::algorithms::fem
