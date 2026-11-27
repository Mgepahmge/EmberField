/**
 * @file src/Backend/FEM/Element/Geometry.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现尺度归一化带主元映射、母单元外向和相邻侧检查。
 *
 * @details 检查空间、网格和侧拓扑的一致性，并调用 Core 算法计算仿射映射和侧法向，保存可复用的几何结果。
 */
#include <Backend/Mesh/FacetTopology.cuh>

#include <Backend/FEM/Element/Geometry.cuh>
#include <Core/Algorithms/FEM/Geometry.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <numeric>
#include "GeometryAccess.cuh"

namespace emberfield::fem {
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
         * @brief 稳定长度。

         * @param[in] p 向量。

         * @pre 无。

         * @return 欧氏范数。
         * @code
         * auto n=norm(p);
         * @endcode
         */
        double norm(const Point& p) { return std::hypot(p[0], p[1], p[2]); }

    } // namespace
    AffineCellGeometry buildCellGeometry(const FiniteElementSpace& s, std::size_t row, const GeometryOptions& o) {
        validateGeometryOptions(o, s.dimension());
        if (row >= s.cellCount()) {
            throw std::out_of_range("活动单元行越界");
        }
        AffineCellGeometry g;
        g.cell_ = s.cells()[row];
        g.dimension_ = s.dimension();
        const auto d = g.dimension_;
        const auto nodes = s.mesh().connectivity(g.cell_.block_, g.cell_.element_);
        if (nodes.size() != d + 1 || referenceElement(s.elementKey(row)).dofCount() != d + 1) {
            throw std::invalid_argument("仿射几何仅支持Triangle3/Tet4");
        }
        algorithms::fem::AffineGeometryData output;
        algorithms::fem::cellGeometry(s.mesh(), g.cell_, d, o, output);
        g.vertices_.assign(output.vertices_.begin(), output.vertices_.begin() + d + 1);
        g.jacobian_.assign(output.jacobian_.begin(), output.jacobian_.begin() + d * d);
        g.inverseJacobian_.assign(output.inverseJacobian_.begin(), output.inverseJacobian_.begin() + d * d);
        g.edgeScale_ = output.edgeScale_;
        g.normalizedDeterminant_ = output.normalizedDeterminant_;
        g.orientation_ = output.orientation_;
        g.absoluteDeterminant_ = output.absoluteDeterminant_;
        g.measure_ = output.measure_;
        g.conditionEstimate_ = output.conditionEstimate_;
        return g;
    }
    FacetGeometry buildFacetGeometry(const FiniteElementSpace& s, const AffineCellGeometry& g, std::size_t side,
                                     const GeometryOptions& o) {
        validateGeometryOptions(o, s.dimension());
        const auto row = s.cellPosition(g.cell());
        if (!row || g.dimension() != s.dimension()) {
            throw std::invalid_argument("侧几何与母空间不匹配");
        }
        const auto local = referenceElement(s.elementKey(*row)).facetLocalDofs(side);
        FacetGeometry f;
        f.use_ = {g.cell(), side};
        f.dimension_ = g.dimension();
        f.parentLocalDofs_.assign(local.begin(), local.end());
        algorithms::fem::FacetGeometryData output;
        algorithms::fem::facetGeometry(g.cell(), g.vertices(), g.edgeScale(), side, local, o, output);
        f.vertices_.assign(output.vertices_.begin(), output.vertices_.begin() + local.size());
        f.normal_ = output.normal_;
        f.surfaceJacobian_ = output.surfaceJacobian_;
        f.measure_ = output.measure_;
        return f;
    }
    const FacetGeometry& PreparedGeometry::exteriorFacet(std::size_t i) const {
        const auto& f = exterior_.at(i);
        if (!f) {
            throw std::invalid_argument("请求的侧不是活动域外侧");
        }
        return *f;
    }
    std::shared_ptr<const PreparedGeometry> buildPreparedGeometry(std::shared_ptr<const FiniteElementSpace> space,
                                                                  const GeometryOptions& o, std::size_t maxCells,
                                                                  std::size_t maxFacetUses) {
        return detail::GeometryAccess::build(std::move(space), o, maxCells, maxFacetUses, {});
    }
    std::shared_ptr<const PreparedGeometry>
    detail::GeometryAccess::build(std::shared_ptr<const FiniteElementSpace> space, const GeometryOptions& o,
                                  std::size_t maxCells, std::size_t maxFacetUses,
                                  std::shared_ptr<const mesh::FacetTopology> topology) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::fem::buildPreparedGeometry", emberfield::NvtxColor::Green);
        if (!space || !maxCells || !maxFacetUses) {
            throw std::invalid_argument("空间不能为空且几何限额必须为正");
        }
        validateGeometryOptions(o, space->dimension());
        if (space->cellCount() > maxCells) {
            throw EvaluationError(EvaluationCode::PreparationLimit, EvaluationStage::Geometry, "活动单元超过限额");
        }
        std::size_t visits = 0;
        for (std::size_t row = 0; row < space->cellCount(); ++row) {
            const auto sides = referenceElement(space->elementKey(row)).facetCount();
            if (sides > maxFacetUses - visits) {
                throw EvaluationError(EvaluationCode::PreparationLimit, EvaluationStage::Geometry, "侧use超过限额");
            }
            visits += sides;
        }
        auto p = std::shared_ptr<PreparedGeometry>(new PreparedGeometry);
        p->space_ = std::move(space);
        p->options_ = o;
        p->cells_.reserve(p->space_->cellCount());
        for (std::size_t row = 0; row < p->space_->cellCount(); ++row) {
            p->cells_.push_back(buildCellGeometry(*p->space_, row, o));
        }
        p->topology_ = topology ? std::move(topology)
                                : std::make_shared<const mesh::FacetTopology>(
                                      mesh::buildFacetTopology(p->space_->mesh(), p->space_->cells(), maxFacetUses));
        if (!p->topology_->unsupported_.empty()) {
            fail(EvaluationCode::NonmanifoldTopology, "未知单元侧布局", p->topology_->unsupported_[0]);
        }
        p->exterior_.resize(p->topology_->facets_.size());
        for (std::size_t i = 0; i < p->topology_->facets_.size(); ++i) {
            const auto& uses = p->topology_->facets_[i].uses_;
            if (uses.empty() || uses.size() > 2) {
                throw EvaluationError(EvaluationCode::NonmanifoldTopology, EvaluationStage::Geometry, "活动侧非流形");
            }
            const auto make = [&](mesh::FacetUse use) {
                const auto row = p->space_->cellPosition(use.cell_);
                if (!row) {
                    throw std::logic_error("拓扑包含非活动单元");
                }
                return buildFacetGeometry(*p->space_, p->cells_[*row], use.localSide_, o);
            };
            auto first = make(uses[0]);
            if (uses.size() == 1) {
                p->exterior_[i] = std::move(first);
                continue;
            }
            const auto second = make(uses[1]);
            Point sum{};
            for (unsigned k = 0; k < 3; ++k) {
                sum[k] = first.normal()[k] + second.normal()[k];
            }
            const double relative =
                std::abs(first.measure() - second.measure()) / std::max(first.measure(), second.measure());
            if (norm(sum) > o.normalTolerance_ || relative > o.normalTolerance_ || uses[0].cell_ == uses[1].cell_) {
                fail(EvaluationCode::InconsistentNeighbors, "共享侧两母单元不在相反半空间或测度不相容", uses[0].cell_,
                     uses[0].localSide_);
            }
        }
        return p;
    }
} // namespace emberfield::fem
