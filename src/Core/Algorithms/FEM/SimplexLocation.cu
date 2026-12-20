#include <Core/Algorithms/FEM/SimplexLocation.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace emberfield::algorithms::fem {
    double simplexLocationTolerance(const std::array<double, 3>& point, double tolerance) {
        const double effective = tolerance +
            64 * std::numeric_limits<double>::epsilon() *
                std::max({1., std::abs(point[0]), std::abs(point[1]), std::abs(point[2])});
        if (!std::isfinite(effective)) {
            throw std::invalid_argument("定位有效容差溢出");
        }
        return effective;
    }

    std::array<double, 3> interpolateSimplexPoint(SimplexVertices vertices, const std::array<double, 4>& weights) {
        std::array<double, 3> point{};
        for (std::size_t a = 0; a < vertices.size(); ++a) {
            for (int k = 0; k < 3; ++k) {
                point[k] += weights[a] * vertices[a][k];
            }
        }
        return point;
    }

    namespace {
        using Point = std::array<double, 3>;

        /*!
         * @brief 三维平方距离。
         * @param[in] a 点。
         * @param[in] b 点。
         * @pre 有限。
         * @return 平方距离。
         * @code
         * auto d=distance(a,b);
         * @endcode
         */
        double distance(const Point& a, const Point& b) {
            double s = 0;
            for (int k = 0; k < 3; ++k) {
                s += (a[k] - b[k]) * (a[k] - b[k]);
            }
            return s;
        }

        /*!
         * @brief 单纯形闭包最近点：枚举非空面，在面仿射空间投影并检查重心系数。
         * @param[in] vertices 有序顶点。
         * @param[in] p 查询。
         * @pre 非退化三角形或四面体。
         * @return 非负重心权重；枚举最多15个面。
         * @code
         * auto w=closest(v,p);
         * @endcode
         */
        std::array<double, 4> closest(std::span<const Point> vertices, const Point& p) {
            std::array<double, 4> best{};
            double bestDistance = INFINITY;
            for (unsigned mask = 1; mask < (1u << vertices.size()); ++mask) {
                std::array<unsigned, 4> ids{};
                unsigned count = 0;
                for (unsigned i = 0; i < vertices.size(); ++i) {
                    if (mask & (1u << i)) {
                        ids[count++] = i;
                    }
                }
                double matrix[3][4]{};
                const auto& origin = vertices[ids[0]];
                const auto n = count - 1;
                for (unsigned i = 0; i < n; ++i) {
                    for (unsigned j = 0; j < n; ++j) {
                        for (int k = 0; k < 3; ++k) {
                            matrix[i][j] +=
                                (vertices[ids[i + 1]][k] - origin[k]) * (vertices[ids[j + 1]][k] - origin[k]);
                        }
                    }
                    for (int k = 0; k < 3; ++k) {
                        matrix[i][n] += (vertices[ids[i + 1]][k] - origin[k]) * (p[k] - origin[k]);
                    }
                }
                bool valid = true;
                for (unsigned k = 0; k < n; ++k) {
                    unsigned pivot = k;
                    for (unsigned j = k + 1; j < n; ++j) {
                        if (std::abs(matrix[j][k]) > std::abs(matrix[pivot][k])) {
                            pivot = j;
                        }
                    }
                    if (matrix[pivot][k] == 0) {
                        valid = false;
                        break;
                    }
                    for (unsigned j = k; j <= n; ++j) {
                        std::swap(matrix[k][j], matrix[pivot][j]);
                    }
                    double divisor = matrix[k][k];
                    for (unsigned j = k; j <= n; ++j) {
                        matrix[k][j] /= divisor;
                    }
                    for (unsigned i = 0; i < n; ++i) {
                        if (i != k) {
                            const double factor = matrix[i][k];
                            for (unsigned j = k; j <= n; ++j) {
                                matrix[i][j] -= factor * matrix[k][j];
                            }
                        }
                    }
                }
                if (!valid) {
                    continue;
                }
                std::array<double, 4> w{};
                w[ids[0]] = 1;
                for (unsigned i = 0; i < n; ++i) {
                    w[ids[i + 1]] = matrix[i][n];
                    w[ids[0]] -= matrix[i][n];
                }
                for (double x : w) {
                    if (x < 0 || !std::isfinite(x)) {
                        valid = false;
                    }
                }
                if (!valid) {
                    continue;
                }
                const auto q = interpolateSimplexPoint(vertices, w);
                const double d = distance(p, q);
                if (d < bestDistance) {
                    bestDistance = d;
                    best = w;
                }
            }
            return best;
        }
    } // namespace

    /*!
     * @brief 建立平衡AABB树。
     * @param[in] first 起始叶。
     * @param[in] end 结束叶。
     * @pre 非空段。
     * @return 树节点。
     * @code
     * auto
     * root=tree(0,n);
     * @endcode
     */
    void buildSimplexTree(std::span<const SimplexVertices> cells, std::vector<std::size_t>& order,
                          std::vector<SimplexBox>& boxes, std::size_t first, std::size_t end) {
        SimplexBox b;
        b.first_ = first;
        b.end_ = end;
        b.low_.fill(INFINITY);
        b.high_.fill(-INFINITY);
        for (auto i = first; i < end; ++i) {
            for (const auto& p : cells[order[i]]) {
                for (int k = 0; k < 3; ++k) {
                    b.low_[k] = std::min(b.low_[k], p[k]);
                    b.high_[k] = std::max(b.high_[k], p[k]);
                }
            }
        }
        const auto index = boxes.size();
        boxes.push_back(b);
        if (end - first > 8) {
            int axis = 0;
            for (int k = 1; k < 3; ++k) {
                if (b.high_[k] - b.low_[k] > b.high_[axis] - b.low_[axis]) {
                    axis = k;
                }
            }
            const auto middle = first + (end - first) / 2;
            std::nth_element(order.begin() + first, order.begin() + middle, order.begin() + end, [&](auto a, auto c) {
                const auto& va = cells[a];
                const auto& vc = cells[c];
                double sa = 0, sc = 0;
                for (auto p : va) {
                    sa += p[axis];
                }
                for (auto p : vc) {
                    sc += p[axis];
                }
                return sa < sc || (sa == sc && a < c);
            });
            const auto left = boxes.size();
            buildSimplexTree(cells, order, boxes, first, middle);
            const auto right = boxes.size();
            buildSimplexTree(cells, order, boxes, middle, end);
            boxes[index].left_ = left;
            boxes[index].right_ = right;
        }
    }

    /*!
     * @brief 查询容差内单元，按最小行选择，防止材料界面歧义。
     * @param[in] index 子树。
     * @param[in] p 点。
     * @param[in] tolerance 米制容差。
     * @param[in] row 最佳行。
     * @param[in] weights 重心系数。
     * @pre 已建树。
     * @note 无返回值。
     * @code
     * locate(0,p,tol,row,w);
     * @endcode
     */
    void locateSimplex(std::span<const SimplexVertices> cells, std::span<const std::size_t> order,
                       std::span<const SimplexBox> boxes, std::size_t index, const Point& p, double tolerance,
                       std::size_t& row, std::array<double, 4>& weights) {
        const auto& b = boxes[index];
        for (int k = 0; k < 3; ++k) {
            if (p[k] < b.low_[k] - tolerance || p[k] > b.high_[k] + tolerance) {
                return;
            }
        }
        if (b.left_ != SIZE_MAX) {
            locateSimplex(cells, order, boxes, b.left_, p, tolerance, row, weights);
            locateSimplex(cells, order, boxes, b.right_, p, tolerance, row, weights);
            return;
        }
        for (auto i = b.first_; i < b.end_; ++i) {
            const auto r = order[i];
            if (r >= row) {
                continue;
            }
            const auto& v = cells[r];
            auto w = closest(v, p);
            const auto q = interpolateSimplexPoint(v, w);
            if (std::sqrt(distance(q, p)) <= tolerance) {
                row = r;
                weights = w;
            }
        }
    }
} // namespace emberfield::algorithms::fem
