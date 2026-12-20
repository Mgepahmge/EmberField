/**
 * @file src/Core/Algorithms/FEM/Geometry.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 单纯形映射及外法向数值算法，不分配动态存储。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#include <Core/Algorithms/FEM/Geometry.cuh>
#include <algorithm>
#include <cmath>

namespace emberfield::fem {
    void validateGeometryOptions(const GeometryOptions& o, unsigned d) {
        if ((d != 2 && d != 3) || (o.frame_ != GeometryFrame::PlanarXY && o.frame_ != GeometryFrame::SolidXYZ) ||
            (d == 2) != (o.frame_ == GeometryFrame::PlanarXY) || !std::isfinite(o.coordinateScale_) ||
            o.coordinateScale_ <= 0 || !std::isfinite(o.planarTolerance_) || o.planarTolerance_ < 0 ||
            !std::isfinite(o.detTolerance_) || o.detTolerance_ <= 0 || o.detTolerance_ >= 1 ||
            !std::isfinite(o.maxCondition_) || o.maxCondition_ < d || !std::isfinite(o.normalTolerance_) ||
            o.normalTolerance_ <= 0 || o.normalTolerance_ >= 1) {
            throw std::invalid_argument("几何策略与空间维数不相容或数值阈值非法");
        }
    }
} // namespace emberfield::fem

namespace emberfield::algorithms::fem {
    using emberfield::fem::EvaluationCode;
    using emberfield::fem::EvaluationError;
    using emberfield::fem::EvaluationStage;

    namespace {
        using Point = std::array<double, 3>;

        /*!
         * @brief 统一抛出几何失败。
         * @param[in] code 代码。
         * @param[in] message 描述。
         * @param[in] cell 单元。
         * @param[in] side 可选侧。
         * @pre 无。
         * @note 无返回；总是抛异常。
         * @code
         * fail(code,"退化",cell);
         * @endcode
         */
        [[noreturn]] void fail(EvaluationCode code, const char* message, mesh::CellRef cell,
                               std::optional<std::size_t> side = {}) {
            throw EvaluationError(code, EvaluationStage::Geometry, message, cell, side);
        }

        /*!
         * @brief 向量差。
         * @param[in] a 被减数。
         * @param[in] b 减数。
         * @pre 无。
         * @return 三分量差。
         * @code
         * auto d=difference(a,b);
         * @endcode
         */
        Point difference(const Point& a, const Point& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

        /*!
         * @brief 稳定长度。
         * @param[in] p 向量。
         * @pre 无。
         * @return 欧氏范数。
         * @code
         * auto n=norm(p);
         * @endcode
         */
        double norm(const Point& p) { return std::hypot(p[0], p[1], p[2]); }

        /*!
         * @brief 内积。
         * @param[in] a 向量。
         * @param[in] b 向量。
         * @pre 有限且乘加可表示。
         * @return 内积。
         * @code
         * auto s=dot(a,b);
         * @endcode
         */
        double dot(const Point& a, const Point& b) { return std::fma(a[0], b[0], std::fma(a[1], b[1], a[2] * b[2])); }

        /*!
         * @brief 从扩展精度恢复正double测度，避免非必要的中间范围问题。
         * @param[in] value 正测度。
         * @param[in] cell 身份。
         * @param[in] side 可选侧。
         * @pre 无。
         * @return 有限正double，否则抛EvaluationError。
         * @code
         * auto v=positive(value,cell);
         * @endcode
         */
        double positive(long double value, mesh::CellRef cell, std::optional<std::size_t> side = {}) {
            const auto result = static_cast<double>(value);
            if (!std::isfinite(result)) {
                fail(EvaluationCode::NumericalOverflow, "几何测度溢出", cell, side);
            }
            if (!(result > 0)) {
                fail(EvaluationCode::NumericalUnderflow, "正几何测度不可表示", cell, side);
            }
            return result;
        }
    } // namespace

    void cellGeometry(const mesh::Mesh& mesh, mesh::CellRef cell, unsigned d, const emberfield::fem::GeometryOptions& o,
                      AffineGeometryData& g) {
        g = AffineGeometryData{};
        g.cell_ = cell;
        g.dimension_ = d;
        auto nodes = mesh.connectivity(cell.block_, cell.element_);
        std::size_t vertex = 0;
        for (auto node : nodes) {
            Point p = mesh.data().nodes_.at(node).position_;
            for (auto& x : p) {
                x *= o.coordinateScale_;
                if (!std::isfinite(x)) {
                    fail(EvaluationCode::CoordinateRange, "米制坐标非有限", g.cell_);
                }
            }
            if (d == 2) {
                if (std::abs(p[2]) > o.planarTolerance_) {
                    fail(EvaluationCode::NonplanarCell, "节点超出XY平面容差", g.cell_);
                }
                p[2] = 0;
            }
            g.vertices_[vertex++] = p;
        }
        for (std::size_t a = 0; a < (d + 1); ++a) {
            for (std::size_t b = 0; b < a; ++b) {
                auto edge = difference(g.vertices_[a], g.vertices_[b]);
                const double length = norm(edge);
                if (!std::isfinite(length)) {
                    fail(EvaluationCode::CoordinateRange, "边长不可表示", g.cell_);
                }
                g.edgeScale_ = std::max(g.edgeScale_, length);
            }
        }
        if (g.edgeScale_ == 0) {
            fail(EvaluationCode::DegenerateCell, "单元全部顶点重合", g.cell_);
        }
        std::array<double, 9> lu{}, inv{};
        std::array<unsigned, 3> permutation{0, 1, 2};
        for (unsigned i = 0; i < d; ++i) {
            for (unsigned j = 0; j < d; ++j) {
                const double value = g.vertices_[j + 1][i] - g.vertices_[0][i];
                g.jacobian_[i * d + j] = value;
                lu[i * d + j] = value / g.edgeScale_;
            }
        }
        double det = 1;
        // 对归一化矩阵作部分主元LU；单元原局部顺序不随主元交换变化。
        for (unsigned k = 0; k < d; ++k) {
            unsigned pivot = k;
            for (unsigned i = k + 1; i < d; ++i) {
                if (std::abs(lu[i * d + k]) > std::abs(lu[pivot * d + k])) {
                    pivot = i;
                }
            }
            if (lu[pivot * d + k] == 0) {
                fail(EvaluationCode::DegenerateCell, "单元Jacobian奇异", g.cell_);
            }
            if (pivot != k) {
                for (unsigned j = 0; j < d; ++j) {
                    std::swap(lu[k * d + j], lu[pivot * d + j]);
                }
                std::swap(permutation[k], permutation[pivot]);
                det = -det;
            }
            det *= lu[k * d + k];
            for (unsigned i = k + 1; i < d; ++i) {
                lu[i * d + k] /= lu[k * d + k];
                for (unsigned j = k + 1; j < d; ++j) {
                    lu[i * d + j] = std::fma(-lu[i * d + k], lu[k * d + j], lu[i * d + j]);
                }
            }
        }
        if (!std::isfinite(det) || std::abs(det) <= o.detTolerance_) {
            fail(EvaluationCode::DegenerateCell, "归一化行列式低于门槛", g.cell_);
        }
        g.normalizedDeterminant_ = det;
        g.orientation_ = det > 0 ? 1 : -1;
        for (unsigned col = 0; col < d; ++col) {
            std::array<double, 3> solution{};
            for (unsigned i = 0; i < d; ++i) {
                solution[i] = permutation[i] == col ? 1 : 0;
                for (unsigned j = 0; j < i; ++j) {
                    solution[i] -= lu[i * d + j] * solution[j];
                }
            }
            for (int i = static_cast<int>(d) - 1; i >= 0; --i) {
                for (unsigned j = i + 1; j < d; ++j) {
                    solution[i] -= lu[i * d + j] * solution[j];
                }
                solution[i] /= lu[i * d + i];
                inv[i * d + col] = solution[i];
            }
        }
        double normA = 0, normInv = 0;
        for (unsigned i = 0; i < d * d; ++i) {
            normA = std::hypot(normA, g.jacobian_[i] / g.edgeScale_);
            normInv = std::hypot(normInv, inv[i]);
            g.inverseJacobian_[i] = inv[i] / g.edgeScale_;
            if (!std::isfinite(g.inverseJacobian_[i])) {
                fail(EvaluationCode::NumericalOverflow, "逆映射不可表示", g.cell_);
            }
        }
        g.conditionEstimate_ = normA * normInv;
        if (!std::isfinite(g.conditionEstimate_) || g.conditionEstimate_ > o.maxCondition_) {
            fail(EvaluationCode::IllConditionedCell, "Jacobian条件数超过上限", g.cell_);
        }
        long double physical = std::abs(static_cast<long double>(det));
        for (unsigned i = 0; i < d; ++i) {
            physical *= g.edgeScale_;
        }
        g.absoluteDeterminant_ = positive(physical, g.cell_);
        g.measure_ = positive(physical / (d == 2 ? 2 : 6), g.cell_);
    }

    void facetGeometry(mesh::CellRef cell, std::span<const std::array<double, 3>> vertices, double edgeScale,
                       std::size_t side, std::span<const std::size_t> local, const emberfield::fem::GeometryOptions& o,
                       FacetGeometryData& f) {
        f = FacetGeometryData{};
        f.dimension_ = static_cast<unsigned>(vertices.size() - 1);
        for (std::size_t i = 0; i < local.size(); ++i) {
            f.vertices_[i] = vertices[local[i]];
        }
        const Point u = difference(f.vertices_[1], f.vertices_[0]);
        const double uLength = norm(u);
        if (!(uLength > 0) || !std::isfinite(uLength)) {
            fail(EvaluationCode::DegenerateCell, "侧边长非法", cell, side);
        }
        Point n{};
        if (f.dimension_ == 2) {
            n = {u[1] / uLength, -u[0] / uLength, 0};
            f.surfaceJacobian_ = uLength;
        }
        else {
            const auto v = difference(f.vertices_[2], f.vertices_[0]);
            const double vLength = norm(v);
            if (!(vLength > 0) || !std::isfinite(vLength)) {
                fail(EvaluationCode::DegenerateCell, "侧面边长非法", cell, side);
            }
            Point a{}, b{};
            for (unsigned i = 0; i < 3; ++i) {
                a[i] = u[i] / uLength;
                b[i] = v[i] / vLength;
            }
            n = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            const double length = norm(n);
            if (!(length > 0) || !std::isfinite(length)) {
                fail(EvaluationCode::DegenerateCell, "侧面叉积退化", cell, side);
            }
            f.surfaceJacobian_ = positive(static_cast<long double>(uLength) * vLength * length, cell, side);
            for (auto& x : n) {
                x /= length;
            }
        }
        f.measure_ = positive(static_cast<long double>(f.surfaceJacobian_) / (f.dimension_ == 2 ? 1 : 2), cell, side);
        std::size_t opposite = 0;
        while (std::find(local.begin(), local.end(), opposite) != local.end()) {
            ++opposite;
        }
        auto offset = difference(vertices[opposite], f.vertices_[0]);
        for (auto& x : offset) {
            x /= edgeScale;
        }
        const double sign = dot(n, offset);
        if (!std::isfinite(sign) || std::abs(sign) <= o.detTolerance_) {
            fail(EvaluationCode::OrientationUnresolved, "无法稳定确定外法向", cell, side);
        }
        if (sign > 0) {
            for (auto& x : n) {
                x = -x;
            }
        }
        if (std::abs(norm(n) - 1) > o.normalTolerance_) {
            fail(EvaluationCode::OrientationUnresolved, "侧法向单位长度检查失败", cell, side);
        }
        for (std::size_t i = 1; i < local.size(); ++i) {
            auto tangent = difference(f.vertices_[i], f.vertices_[0]);
            const auto length = norm(tangent);
            for (auto& x : tangent) {
                x /= length;
            }
            if (std::abs(dot(n, tangent)) > o.normalTolerance_) {
                fail(EvaluationCode::OrientationUnresolved, "侧法向与切向不正交", cell, side);
            }
        }
        f.normal_ = n;
    }

    bool compatibleFacetGeometry(const std::array<double, 3>& firstNormal, double firstMeasure,
                                 const std::array<double, 3>& secondNormal, double secondMeasure, double tolerance) {
        Point sum{};
        for (std::size_t k = 0; k < sum.size(); ++k) {
            sum[k] = firstNormal[k] + secondNormal[k];
        }
        const auto relative = std::abs(firstMeasure - secondMeasure) / std::max(firstMeasure, secondMeasure);
        return !(norm(sum) > tolerance || relative > tolerance);
    }
} // namespace emberfield::algorithms::fem
