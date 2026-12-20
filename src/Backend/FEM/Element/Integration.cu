/**
 * @file src/Backend/FEM/Element/Integration.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现参考基与米制仿射映射的组合，严格区分体与侧。
 *
 * @details 把参考单元的形函数值和积分权重映射到物理单元或母单元的侧，供后续热积分使用。
 */
#include <Backend/FEM/Element/ReferenceElement.cuh>

#include <Backend/FEM/Element/Integration.cuh>
#include <Core/Algorithms/FEM/Integration.cuh>
#include <limits>

namespace emberfield::fem {
    namespace {
        /*!
         * @brief 检查表长度乘法。
         * @param[in] a 行数。
         * @param[in] b 列数。
         * @pre 无。
         * @return 乘积；溢出抛length_error。
         * @code
         * auto n=product(q,n);
         * @endcode
         */
        std::size_t product(std::size_t a, std::size_t b) {
            if (b && a > std::numeric_limits<std::size_t>::max() / b) {
                throw std::length_error("积分表大小溢出");
            }
            return a * b;
        }
    } // namespace

    CellIntegrationData evaluateCellIntegration(std::shared_ptr<const PreparedGeometry> geometry, std::size_t row,
                                                unsigned degree) {
        if (!geometry) {
            throw std::invalid_argument("几何对象不能为空");
        }
        const auto& g = geometry->cells().at(row);
        const auto key = geometry->space()->elementKey(row);
        const auto& rule = quadratureRule(key.family_, degree);
        auto basis = evaluateBasis(key, rule.points());
        CellIntegrationData t;
        t.space_ = geometry->space();
        t.cellRow_ = row;
        t.dimension_ = g.dimension();
        t.exactDegree_ = rule.exactDegree();
        const auto d = t.dimension_;
        const auto n = basis.dofCount_;
        const auto qCount = rule.points().size();
        t.points_.resize(qCount);
        t.physicalWeights_.resize(qCount);
        if (basis.values_.size() != product(qCount, n) || basis.gradients_.size() != product(product(qCount, n), d)) {
            throw std::logic_error("参考基表形状不一致");
        }
        t.values_ = std::move(basis.values_);
        t.gradients_.resize(product(product(qCount, n), d));
        algorithms::fem::mapCellIntegration(
            d, n, {g.cell(), g.vertices(), g.jacobian(), g.inverseJacobian(), g.absoluteDeterminant()}, rule.points(),
            rule.weights(), basis.gradients_, {t.points_, t.physicalWeights_, t.gradients_});
        return t;
    }

    FacetIntegrationData evaluateFacetIntegration(std::shared_ptr<const PreparedGeometry> geometry, std::size_t index,
                                                  unsigned degree) {
        if (!geometry) {
            throw std::invalid_argument("几何对象不能为空");
        }
        const auto& f = geometry->exteriorFacet(index);
        const auto& rule =
            quadratureRule(f.dimension() == 2 ? mesh::CellFamily::Segment : mesh::CellFamily::Triangle, degree);
        FacetIntegrationData t;
        t.space_ = geometry->space();
        t.use_ = f.use();
        t.facetIndex_ = index;
        const auto row = t.space_->cellPosition(t.use_.cell_);
        if (!row) {
            throw std::logic_error("外侧母单元不属于空间");
        }
        t.cellRow_ = *row;
        t.dimension_ = f.dimension();
        t.exactDegree_ = rule.exactDegree();
        t.parentLocalDofs_ = f.parentLocalDofs();
        const auto n = t.parentLocalDofs_.size(), qCount = rule.points().size();
        t.points_.resize(qCount);
        t.physicalWeights_.resize(qCount);
        t.normals_.assign(qCount, f.normal());
        t.traceValues_.resize(product(qCount, n));
        algorithms::fem::mapFacetIntegration(t.dimension_, t.use_, f.vertices(), f.surfaceJacobian(), rule.points(),
                                             rule.weights(), {t.points_, t.physicalWeights_, t.traceValues_});
        return t;
    }
} // namespace emberfield::fem
