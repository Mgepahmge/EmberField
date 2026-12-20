/**
 * @file src/Backend/FEM/Element/ReferenceElement.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为参考基求值分配独立表。
 *
 * @details 向上层提供有限元计算入口，管理准备阶段产生的数据。
 */
#include <Backend/FEM/Element/ReferenceElement.cuh>
#include <Core/Algorithms/FEM/ReferenceElement.cuh>
#include <limits>
#include <stdexcept>

namespace emberfield::fem {
    BasisTable evaluateBasis(const ElementKey& key, std::span<const std::array<double, 3>> points) {
        const auto& element = referenceElement(key);
        const auto n = element.dofCount();
        const auto d = element.dimension();
        const auto max = std::numeric_limits<std::size_t>::max();
        if (points.size() > max / n || points.size() * n > max / d) {
            throw std::length_error("参考基函数表长度溢出");
        }
        BasisTable result{points.size(), n, d, {}, {}};
        result.values_.resize(points.size() * n);
        result.gradients_.resize(points.size() * n * d);
        algorithms::fem::evaluateBasis(key, points, result.values_, result.gradients_);
        return result;
    }
} // namespace emberfield::fem
