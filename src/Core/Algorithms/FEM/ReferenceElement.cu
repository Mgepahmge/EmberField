/**
 * @file src/Core/Algorithms/FEM/ReferenceElement.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用输出的参考线性基求值。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#include <Core/Algorithms/FEM/ReferenceElement.cuh>
#include <cmath>
#include <stdexcept>

namespace emberfield::algorithms::fem {
    void evaluateBasis(const emberfield::fem::ElementKey& key, std::span<const std::array<double, 3>> points,
                       std::span<double> values, std::span<double> gradients) {
        const auto& element = emberfield::fem::referenceElement(key);
        const auto n = element.dofCount();
        const auto d = element.dimension();
        for (std::size_t q = 0; q < points.size(); ++q) {
            const auto& p = points[q];
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) || (d == 2 && p[2] != 0)) {
                throw std::invalid_argument("参考坐标必须有限，二维第三分量必须为零");
            }
            // 保留解析线性多项式；不将外插坐标裁剪到参考域。
            double first = 1;
            for (unsigned k = 0; k < d; ++k) {
                first -= p[k];
                values[q * n + k + 1] = p[k];
            }
            if (!std::isfinite(first)) {
                throw std::overflow_error("参考形函数求值溢出");
            }
            values[q * n] = first;
            for (std::size_t a = 0; a < n; ++a) {
                for (unsigned k = 0; k < d; ++k) {
                    gradients[(q * n + a) * d + k] = a == 0 ? -1 : (a == k + 1 ? 1 : 0);
                }
            }
        }
    }
} // namespace emberfield::algorithms::fem
