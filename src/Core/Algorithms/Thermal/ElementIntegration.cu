/**
 * @file src/Core/Algorithms/Thermal/ElementIntegration.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用积分表与可写输出的局部积分算法。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */

/**
 * @namespace emberfield::algorithms::thermal
 * @brief 组织热单元积分、候选时间步计算和后向欧拉更新。
 */

#include <Core/Algorithms/Thermal/ElementIntegration.cuh>
#include <Core/DataStructure/FEM/EvaluationError.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace emberfield::algorithms::thermal {
    namespace {
        /*!
         * @brief 校验厚度因子。
         * @param[in] d 母元维数。
         * @param[in] s 厚度/1。
         * @pre 无。
         * @note 无返回值；非法参数invalid_argument。
         * @code
         * section(2,s);
         * @endcode
         */
        void section(unsigned d, double s) {
            if (!std::isfinite(s) || s <= 0 || (d == 3 && s != 1) || (d != 2 && d != 3)) {
                throw std::invalid_argument("二维厚度必须正有限，三维sectionScale必须为1");
            }
        }

        /*!
         * @brief 校验系数采样。
         * @param[in] v 样本。
         * @param[in] q 点数。
         * @param[in] range 0有符号/1非负/2正。
         * @pre 无。
         * @note 无返回值；非法形状/值invalid_argument。
         * @code
         * samples(k,q,2);
         * @endcode
         */
        void samples(std::span<const double> v, std::size_t q, int range) {
            if (v.size() != q || !q) {
                throw std::invalid_argument("系数样本与积分点数不一致");
            }
            for (auto x : v) {
                if (!std::isfinite(x) || (range == 1 && x < 0) || (range == 2 && x <= 0)) {
                    throw std::invalid_argument("系数样本非有限或物理范围非法");
                }
            }
        }

        /*!
         * @brief 检查并恢复局部数值。
         * @param[in] x 扩展精度候选。
         * @param[in] cell 身份。
         * @param[in] side 可选侧。
         * @param[in] q 点序。
         * @param[in] positive 是否要求有效正尺度。
         * @pre 无。
         * @return 有限结果；失败EvaluationError。
         * @code
         * auto v=number(x,c,{},q);
         * @endcode
         */
        double number(long double x, mesh::CellRef cell, std::optional<std::size_t> side, std::size_t q,
                      bool positive = false) {
            const double result = static_cast<double>(x);
            if (!std::isfinite(result) || (positive && result <= 0)) {
                throw fem::EvaluationError(result == 0 ? fem::EvaluationCode::NumericalUnderflow
                                                       : fem::EvaluationCode::NumericalOverflow,
                                           fem::EvaluationStage::Element, "局部热积分乘加不可表示", cell, side, q);
            }
            return result;
        }

        /*!
         * @brief 镜像上三角。
         * @param[in] m 矩阵。
         * @param[in] n 维数。
         * @pre 形状正确。
         * @note 原地修改，无返回值。
         * @code
         * mirror(m,n);
         * @endcode
         */
        void mirror(std::span<double> m, std::size_t n) {
            for (std::size_t a = 0; a < n; ++a) {
                for (std::size_t b = a + 1; b < n; ++b) {
                    m[b * n + a] = m[a * n + b];
                }
            }
        }
    } // namespace

    emberfield::thermal::MaterialElementStatus
    integrateMaterialElement(emberfield::thermal::IntegrationView t,
                             std::span<const emberfield::thermal::MaterialPointSample> samples, double scale,
                             std::span<double> conductivity, std::span<double> capacity, std::span<double> storage) {
        using emberfield::thermal::MaterialElementCode;
        const auto n = t.dofs_;
        const auto q = t.points_;
        const bool transient = !capacity.empty();
        if ((t.dimension_ != 2 && t.dimension_ != 3) || n != t.dimension_ + 1 || t.side_ || q == 0 ||
            q > std::numeric_limits<unsigned>::max() ||
            q > std::numeric_limits<std::size_t>::max() / n / t.dimension_ || t.degree_ < (transient ? 2u : 1u) ||
            samples.size() != q || t.weights_.size() != q || t.gradients_.size() != q * n * t.dimension_ ||
            conductivity.size() != n * n ||
            (transient ? capacity.size() != n * n || storage.size() != n || t.values_.size() != q * n
                       : !storage.empty())) {
            throw std::invalid_argument("物性单元积分的主机视图或输出形状非法");
        }
        if (!std::isfinite(scale) || scale <= 0 || (t.dimension_ == 3 && scale != 1)) {
            return {MaterialElementCode::invalidScale, 0};
        }
        const auto invalid = operators::element::firstInvalidMaterialPoint(samples, transient);
        if (invalid != q) {
            return {MaterialElementCode::invalidSample, static_cast<unsigned>(invalid)};
        }

        std::vector<double> coefficients(q);
        std::array<double, 16> localConductivity{}, localCapacity{};
        std::array<double, 4> localStorage{};
        double enthalpyError = 0;
        try {
            std::ranges::transform(samples, coefficients.begin(),
                                   [](const auto& sample) { return sample.conductivity_; });
            integrateConductivity(t, coefficients, scale, std::span(localConductivity).first(n * n));
            if (transient) {
                std::ranges::transform(samples, coefficients.begin(),
                                       [](const auto& sample) { return sample.enthalpy_.meanCapacity; });
                integrateCapacity(t, coefficients, scale, std::span(localCapacity).first(n * n));
                std::ranges::transform(samples, coefficients.begin(),
                                       [](const auto& sample) { return sample.enthalpy_.difference; });
                integrateVolumeSource(t, coefficients, scale, std::span(localStorage).first(n));
                long double total = 0;
                for (std::size_t p = 0; p < q; ++p) {
                    total +=
                        static_cast<long double>(scale) * std::abs(t.weights_[p]) * samples[p].enthalpy_.estimatedError;
                }
                enthalpyError = number(total, t.cell_, {}, q);
            }
        }
        catch (const fem::EvaluationError& error) {
            return {error.code() == fem::EvaluationCode::NumericalUnderflow ? MaterialElementCode::numericalUnderflow
                                                                            : MaterialElementCode::numericalOverflow,
                    0};
        }
        std::copy_n(localConductivity.begin(), n * n, conductivity.begin());
        if (transient) {
            std::copy_n(localCapacity.begin(), n * n, capacity.begin());
            std::copy_n(localStorage.begin(), n, storage.begin());
        }
        return {MaterialElementCode::ok, 0, enthalpyError};
    }

    void integrateConductivity(emberfield::thermal::IntegrationView t, std::span<const double> k, double s,
                               std::span<double> out) {
        section(t.dimension_, s);
        samples(k, t.points_, 2);
        const auto n = t.dofs_;
        const auto d = t.dimension_;
        const auto cell = t.cell_;
        if (out.size() != n * n) {
            throw std::invalid_argument("Local matrix output shape mismatch");
        }
        std::fill(out.begin(), out.end(), 0);
        bool nonzero = false;
        for (std::size_t q = 0; q < t.points_; ++q) {
            const long double scale = static_cast<long double>(s) * t.weights_[q] * k[q];
            for (std::size_t a = 0; a < n; ++a) {
                for (std::size_t b = a; b < n; ++b) {
                    long double dot = 0;
                    for (unsigned i = 0; i < d; ++i) {
                        dot += static_cast<long double>(t.gradients_[(q * n + a) * d + i]) *
                            t.gradients_[(q * n + b) * d + i];
                    }
                    const double term = number(scale * dot, cell, {}, q);
                    out[a * n + b] = number(static_cast<long double>(out[a * n + b]) + term, cell, {}, q);
                    nonzero |= term != 0;
                }
            }
        }
        if (!nonzero) {
            throw fem::EvaluationError(fem::EvaluationCode::NumericalUnderflow, fem::EvaluationStage::Element,
                                       "导热刚度整体消失", cell);
        }
        mirror(out, n);
    }

    void integrateCapacity(emberfield::thermal::IntegrationView t, std::span<const double> c, double s,
                           std::span<double> out) {
        section(t.dimension_, s);
        samples(c, t.points_, 2);
        if (t.degree_ < 2) {
            throw std::invalid_argument("一致容量需要二次精确规则");
        }
        const auto n = t.dofs_;
        const auto cell = t.cell_;
        if (out.size() != n * n) {
            throw std::invalid_argument("Local matrix output shape mismatch");
        }
        std::fill(out.begin(), out.end(), 0);
        bool nonzero = false;
        for (std::size_t q = 0; q < t.points_; ++q) {
            const long double scale = static_cast<long double>(s) * t.weights_[q] * c[q];
            for (std::size_t a = 0; a < n; ++a) {
                for (std::size_t b = a; b < n; ++b) {
                    const double term = number(scale * t.values_[q * n + a] * t.values_[q * n + b], cell, {}, q);
                    out[a * n + b] = number(static_cast<long double>(out[a * n + b]) + term, cell, {}, q);
                    nonzero |= term != 0;
                }
            }
        }
        if (!nonzero) {
            throw fem::EvaluationError(fem::EvaluationCode::NumericalUnderflow, fem::EvaluationStage::Element,
                                       "一致容量整体消失", cell);
        }
        mirror(out, n);
    }

    void integrateVolumeSource(emberfield::thermal::IntegrationView t, std::span<const double> source, double s,
                               std::span<double> out) {
        section(t.dimension_, s);
        samples(source, t.points_, 0);
        if (t.degree_ < 1) {
            throw std::invalid_argument("体源需要一次精确规则");
        }
        const auto n = t.dofs_;
        const auto cell = t.cell_;
        if (out.size() != n) {
            throw std::invalid_argument("Local vector output shape mismatch");
        }
        std::fill(out.begin(), out.end(), 0);
        for (std::size_t q = 0; q < t.points_; ++q) {
            for (std::size_t a = 0; a < n; ++a) {
                const long double term = static_cast<long double>(s) * t.weights_[q] * source[q] * t.values_[q * n + a];
                out[a] = number(static_cast<long double>(out[a]) + number(term, cell, {}, q), cell, {}, q);
            }
        }
    }

    void integrateOutwardFlux(emberfield::thermal::IntegrationView t, std::span<const double> flux, double s,
                              std::span<double> out) {
        section(t.dimension_, s);
        samples(flux, t.points_, 0);
        if (t.degree_ < 1) {
            throw std::invalid_argument("热流载荷需要一次精确规则");
        }
        const auto n = t.dofs_;
        if (out.size() != n) {
            throw std::invalid_argument("Local vector output shape mismatch");
        }
        std::fill(out.begin(), out.end(), 0);
        for (std::size_t q = 0; q < t.points_; ++q) {
            for (std::size_t a = 0; a < n; ++a) {
                const long double term = -static_cast<long double>(s) * t.weights_[q] * flux[q] * t.values_[q * n + a];
                out[a] =
                    number(static_cast<long double>(out[a]) + number(term, t.cell_, t.side_, q), t.cell_, t.side_, q);
            }
        }
    }

    void integrateConvection(emberfield::thermal::IntegrationView t, std::span<const double> h,
                             std::span<const double> ambient, double s, std::span<double> matrix,
                             std::span<double> load) {
        section(t.dimension_, s);
        samples(h, t.points_, 1);
        samples(ambient, t.points_, 1);
        if (t.degree_ < 2) {
            throw std::invalid_argument("对流矩阵需要二次精确规则");
        }
        const auto n = t.dofs_;
        if (matrix.size() != n * n || load.size() != n) {
            throw std::invalid_argument("Convection output shape mismatch");
        }
        std::fill(matrix.begin(), matrix.end(), 0);
        std::fill(load.begin(), load.end(), 0);
        bool positive = false, nonzero = false;
        for (std::size_t q = 0; q < t.points_; ++q) {
            positive |= h[q] > 0;
            const long double scale = static_cast<long double>(s) * t.weights_[q] * h[q];
            for (std::size_t a = 0; a < n; ++a) {
                const double f = number(scale * ambient[q] * t.values_[q * n + a], t.cell_, t.side_, q);
                load[a] = number(static_cast<long double>(load[a]) + f, t.cell_, t.side_, q);
                for (std::size_t b = a; b < n; ++b) {
                    const double term =
                        number(scale * t.values_[q * n + a] * t.values_[q * n + b], t.cell_, t.side_, q);
                    matrix[a * n + b] = number(static_cast<long double>(matrix[a * n + b]) + term, t.cell_, t.side_, q);
                    nonzero |= term != 0;
                }
            }
        }
        if (positive && !nonzero) {
            throw fem::EvaluationError(fem::EvaluationCode::NumericalUnderflow, fem::EvaluationStage::Element,
                                       "正对流矩阵整体消失", t.cell_, t.side_);
        }
        mirror(matrix, n);
    }

    void accumulateVolumeSource(std::span<const double> term, std::span<double> load, const std::string& source,
                                emberfield::mesh::CellRef cell) {
        for (std::size_t a = 0; a < load.size(); ++a) {
            load[a] += term[a];
            if (!std::isfinite(load[a])) {
                throw emberfield::fem::EvaluationError(emberfield::fem::EvaluationCode::NumericalOverflow,
                                                       emberfield::fem::EvaluationStage::Element,
                                                       "体源叠加溢出：" + source, cell, {}, {}, a);
            }
        }
    }
} // namespace emberfield::algorithms::thermal
