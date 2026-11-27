/**
 * @file src/Core/DataStructure/FEM/ReferenceElement.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现连续标量P1三角形、四面体的参考布局与解析求值。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#include <Core/DataStructure/FEM/ReferenceElement.cuh>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace emberfield::fem {
    ReferenceElement::ReferenceElement(ElementKey key, unsigned dimension, std::vector<std::array<double, 3>> points,
                                       std::vector<std::size_t> offsets, std::vector<std::size_t> facets) :
        key_(key), dimension_(dimension), interpolationPoints_(std::move(points)), facetOffsets_(std::move(offsets)),
        facetDofs_(std::move(facets)) {}

    std::span<const std::size_t> ReferenceElement::facetLocalDofs(std::size_t localSide) const {
        if (localSide >= facetCount()) {
            throw std::out_of_range("参考单元局部侧号越界");
        }
        return std::span<const std::size_t>(facetDofs_)
            .subspan(facetOffsets_[localSide], facetOffsets_[localSide + 1] - facetOffsets_[localSide]);
    }

    const ReferenceElement& referenceElement(const ElementKey& key) {
        if (key.basisFamily_ != BasisFamily::ContinuousLagrange || key.order_ != 1) {
            throw std::invalid_argument("尚未支持此基族或场插值阶次");
        }
        if (key.family_ == mesh::CellFamily::Triangle) {
            static const ReferenceElement triangle(key, 2, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 2, 4, 6},
                                                   {0, 1, 1, 2, 2, 0});
            return triangle;
        }
        if (key.family_ == mesh::CellFamily::Tetrahedron) {
            static const ReferenceElement tetrahedron(key, 3, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
                                                      {0, 3, 6, 9, 12}, {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3});
            return tetrahedron;
        }
        throw std::invalid_argument("尚未支持此参考有限元拓扑族");
    }

} // namespace emberfield::fem
