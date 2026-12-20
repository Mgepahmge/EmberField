/**
 * @file src/Backend/Thermal/ElementOperations.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理局部结果存储并适配借用积分表。
 *
 * @details 向算例层提供热传导计算接口及运行状态。
 */
#include <Backend/Thermal/ElementOperations.cuh>
#include <Core/Algorithms/Thermal/ElementIntegration.cuh>
#include "LocalResultAccess.cuh"

namespace emberfield::thermal {
    namespace {
        IntegrationView view(const fem::CellIntegrationData& t) {
            return {t.dofCount(),
                    t.pointCount(),
                    t.dimension(),
                    t.exactDegree(),
                    t.physicalWeights(),
                    t.values(),
                    t.gradients(),
                    t.space()->cells()[t.cellRow()],
                    {}};
        }

        IntegrationView view(const fem::FacetIntegrationData& t) {
            return {
                t.dofCount(), t.pointCount(), t.dimension(),     t.exactDegree(), t.physicalWeights(), t.traceValues(),
                {},           t.use().cell_,  t.use().localSide_};
        }
    } // namespace

    LocalMatrix integrateConductivity(const fem::CellIntegrationData& t, std::span<const double> k, double s) {
        const auto n = t.dofCount();
        std::vector<double> out(n * n);
        algorithms::thermal::integrateConductivity(view(t), k, s, out);
        return detail::LocalResultAccess::matrix(n, std::move(out));
    }

    LocalMatrix integrateCapacity(const fem::CellIntegrationData& t, std::span<const double> c, double s) {
        const auto n = t.dofCount();
        std::vector<double> out(n * n);
        algorithms::thermal::integrateCapacity(view(t), c, s, out);
        return detail::LocalResultAccess::matrix(n, std::move(out));
    }

    LocalVector integrateVolumeSource(const fem::CellIntegrationData& t, std::span<const double> source, double s) {
        const auto n = t.dofCount();
        std::vector<double> out(n);
        algorithms::thermal::integrateVolumeSource(view(t), source, s, out);
        return detail::LocalResultAccess::vector(n, std::move(out));
    }

    LocalVector integrateOutwardFlux(const fem::FacetIntegrationData& t, std::span<const double> flux, double s) {
        const auto n = t.dofCount();
        std::vector<double> out(n);
        algorithms::thermal::integrateOutwardFlux(view(t), flux, s, out);
        return detail::LocalResultAccess::vector(n, std::move(out));
    }

    ConvectionContribution integrateConvection(const fem::FacetIntegrationData& t, std::span<const double> h,
                                               std::span<const double> ambient, double s) {
        const auto n = t.dofCount();
        std::vector<double> matrix(n * n), load(n);
        algorithms::thermal::integrateConvection(view(t), h, ambient, s, matrix, load);
        return detail::LocalResultAccess::convection(detail::LocalResultAccess::matrix(n, std::move(matrix)),
                                                     detail::LocalResultAccess::vector(n, std::move(load)));
    }
} // namespace emberfield::thermal
