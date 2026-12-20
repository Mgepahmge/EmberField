/**
 * @file src/Core/Algorithms/FEM/Integration.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 物理积分映射，不分配数组。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */

/**
 * @namespace emberfield::algorithms::fem
 * @brief 建立有限元编号、几何映射、积分点和装配图。
 */

#include <Core/Algorithms/FEM/Integration.cuh>
#include <cmath>

namespace emberfield::algorithms::fem {
    using emberfield::fem::EvaluationCode;
    using emberfield::fem::EvaluationError;
    using emberfield::fem::EvaluationStage;

    namespace {
        /*!
         * @brief 校验实际量有限且正权不消失。
         * @param[in] value 量。
         * @param[in] cell 母单元。
         * @param[in] side 侧。
         * @param[in] q 积分点。
         * @param[in] positive 是否为正权。
         * @pre 无。
         * @return 有限量，否则EvaluationError。
         * @code
         * auto w=checked(w,c,{},q,true);
         * @endcode
         */
        double checked(long double value, mesh::CellRef cell, std::optional<std::size_t> side, std::size_t q,
                       bool positive = false) {
            const double v = static_cast<double>(value);
            if (!std::isfinite(v) || (positive && v <= 0)) {
                throw EvaluationError(positive && v == 0 ? EvaluationCode::NumericalUnderflow
                                                         : EvaluationCode::NonfiniteIntegration,
                                      EvaluationStage::Integration, "实际积分量不可表示", cell, side, q);
            }
            return v;
        }
    } // namespace

    void mapCellIntegration(unsigned d, std::size_t n, AffineMapView g,
                            std::span<const std::array<double, 3>> referencePoints,
                            std::span<const double> referenceWeights, std::span<const double> referenceGradients,
                            PhysicalIntegrationOutput output) {
        auto qCount = referencePoints.size();
        for (std::size_t q = 0; q < qCount; ++q) {
            for (unsigned i = 0; i < d; ++i) {
                long double x = g.vertices_[0][i];
                for (unsigned j = 0; j < d; ++j) {
                    x += static_cast<long double>(g.jacobian_[i * d + j]) * referencePoints[q][j];
                }
                output.points_[q][i] = checked(x, g.cell_, {}, q);
            }
            output.physicalWeights_[q] =
                checked(static_cast<long double>(referenceWeights[q]) * g.determinant_, g.cell_, {}, q, true);
            for (std::size_t a = 0; a < n; ++a) {
                for (unsigned i = 0; i < d; ++i) {
                    long double value = 0;
                    for (unsigned j = 0; j < d; ++j) {
                        value +=
                            static_cast<long double>(g.inverse_[j * d + i]) * referenceGradients[(q * n + a) * d + j];
                    }
                    output.gradients_[(q * n + a) * d + i] = checked(value, g.cell_, {}, q);
                }
            }
        }
    }

    void mapFacetIntegration(unsigned dimension, mesh::FacetUse use, std::span<const std::array<double, 3>> vertices,
                             double surfaceJacobian, std::span<const std::array<double, 3>> referencePoints,
                             std::span<const double> referenceWeights, PhysicalIntegrationOutput output) {
        auto n = vertices.size(), qCount = referencePoints.size();
        for (std::size_t q = 0; q < qCount; ++q) {
            const auto& p = referencePoints[q];
            std::array<double, 3> values{1 - p[0] - (n == 3 ? p[1] : 0), p[0], n == 3 ? p[1] : 0};
            for (std::size_t a = 0; a < n; ++a) {
                output.gradients_[q * n + a] = values[a];
            }
            for (unsigned i = 0; i < dimension; ++i) {
                long double x = 0;
                for (std::size_t a = 0; a < n; ++a) {
                    x += static_cast<long double>(values[a]) * vertices[a][i];
                }
                output.points_[q][i] = checked(x, use.cell_, use.localSide_, q);
            }
            output.physicalWeights_[q] = checked(static_cast<long double>(referenceWeights[q]) * surfaceJacobian,
                                                 use.cell_, use.localSide_, q, true);
        }
    }
} // namespace emberfield::algorithms::fem
