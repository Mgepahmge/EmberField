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
     * @brief 保存包围盒树节点和它覆盖的候选行段。
     *
     * @details
     * low_ 和 high_ 是包含整段几何的三维轴对齐端点。first_ 与 end_
     * 解释同一份行排列的半开区间；左右子节点索引指向同一数组，叶节点用 size_t 的最大值表示空孩子。
     *
     * 节点不拥有几何顶点。查询必须同时借用建树时的顶点序列和最终行排列。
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
    }; // ///< 包围盒、行段和子节点。

    /*!
     * @brief 为三角形或四面体活动行段建立轴对齐包围盒树。
     *
     * @details
     * 扫描当前段顶点以确定三轴包围范围。段长超过八行时选择跨度最大的轴，按轴上顶点坐标和分割中位位置，坐标和相同用原行号决定次序。
     * 两个子段递归写成相邻树的一部分。
     *
     * 节点索引引用持续增长的 boxes 数组；分割会修改 order，但 cells
     * 中的顶点及原行编号不变。初次构建时根节点索引是构建前 boxes 的长度，查询时须使用最终行排列。
     * @param[in] cells 按原活动行编号排列的定长单纯形顶点视图。
     * @param[in,out] order 间接访问 cells 的行号排列。
     * @param[in,out] boxes 附加节点的宿主存储。
     * @param[in] first 本次子树覆盖区间的起点。
     * @param[in] end 本次子树覆盖区间的末端。
     * @pre first 小于 end，且 end 不超过 order 的长度。所有行有效，顶点坐标有限且使用米。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * buildSimplexTree(cells, order, boxes, 0, order.size());
     * @endcode
     */
    void buildSimplexTree(std::span<const SimplexVertices> cells, std::vector<std::size_t>& order,
                          std::vector<SimplexBox>& boxes, std::size_t first, std::size_t end);
    /*!
     * @brief 在包围盒树上寻找容差内行号最小的单纯形。
     *
     * @details
     * 查询以扩张后的包围盒剔除无关子树。在候选叶段上枚举单纯形的非空面，求查询点在各面仿射空间的投影并舍弃越过面边界的重心系数，再选择闭包内的最近点。
     *
     * 若多个单元在容差内，取行号最小者。row 同时作为当前最佳上界；未找到更优行时 row 和 weights 保留传入值。
     * 该规则适用于落在共享侧或共享顶点的监测点。
     * @param[in] cells 建树时按原行编号排列的顶点视图。
     * @param[in] order 建树后保留的行排列。
     * @param[in] boxes 建树得到的节点。
     * @param[in] index 开始搜索的节点下标。
     * @param[in] point 米制三维坐标。
     * @param[in] tolerance 非负米制距离容差。
     * @param[in,out] row 当前最佳原行号，首次搜索可置为 SIZE_MAX。
     * @param[in,out] weights 与 row 对应的四个重心槽。
     * @pre 树、行排列和顶点必须来自同一次构建，且顶点对应非退化三角形或四面体。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * locateSimplex(cells, order, boxes, 0, point, tolerance, row, weights);
     * @endcode
     */
    void locateSimplex(std::span<const SimplexVertices> cells, std::span<const std::size_t> order,
                       std::span<const SimplexBox> boxes, std::size_t index, const std::array<double, 3>& point,
                       double tolerance, std::size_t& row, std::array<double, 4>& weights);
} // namespace emberfield::algorithms::fem
