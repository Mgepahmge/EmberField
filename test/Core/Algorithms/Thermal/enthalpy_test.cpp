#include <Backend/Expression/ScalarFunction.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <Core/Algorithms/Thermal/Enthalpy.cuh>
#include <Core/Operators/Thermal/Enthalpy.cuh>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
    using namespace emberfield;
    using namespace emberfield::thermal;
    using algorithms::thermal::integrateEnthalpy;
    using expression::compileFunction;

    HeatCapacityLaw law(const expression::PreparedFunction& function, double scale = 1) {
        const auto& p = function.program();
        return {{p.instructions.data(), p.segments.data(), p.segments.size(), p.fallback}, scale, 0, 1000};
    }

    TEST(Enthalpy, ConstantCapacityScalingAndAdjacentTemperatures) {
        const auto function = compileFunction({"T", "4", {}});
        const auto material = law(function, 2);
        const auto rising = integrateEnthalpy(material, {300, 350, 1e-12});
        const auto falling = integrateEnthalpy(material, {350, 300, 1e-12});
        const auto close = integrateEnthalpy(material, {300, std::nextafter(300., 301.), 1e-12});
        ASSERT_EQ(rising.status, EnthalpyStatus::ok);
        ASSERT_EQ(falling.status, EnthalpyStatus::ok);
        ASSERT_EQ(close.status, EnthalpyStatus::ok);
        EXPECT_DOUBLE_EQ(rising.difference, 400);
        EXPECT_DOUBLE_EQ(falling.difference, -400);
        EXPECT_DOUBLE_EQ(close.meanCapacity, 8);
        EXPECT_DOUBLE_EQ(close.difference, 8 * (std::nextafter(300., 301.) - 300));
        EXPECT_EQ(rising.estimatedError, 0);
    }

    TEST(Enthalpy, SmoothAnalyticCapacityRequiresRefinement) {
        const auto function = compileFunction({"T", "2 + sin(31*T)", {}});
        const auto result = integrateEnthalpy(law(function), {2, 5, 1e-10});
        ASSERT_EQ(result.status, EnthalpyStatus::ok);
        const double reference = 6 + (std::cos(62.) - std::cos(155.)) / 31;
        EXPECT_NEAR(result.difference, reference, 1e-10);
        EXPECT_NEAR(result.meanCapacity, reference / 3, 4e-11);
        EXPECT_LE(result.estimatedError, 1e-10);
    }

    TEST(Enthalpy, SplitsAtBreakpointsAndUsesRightContinuousCapacityAtEquality) {
        const auto function = compileFunction({"T", "2", {{300, 350, "T - 296"}, {360, 370, "5"}}});
        const auto material = law(function);
        const auto result = integrateEnthalpy(material, {290, 375, 1e-9});
        ASSERT_EQ(result.status, EnthalpyStatus::ok);
        EXPECT_NEAR(result.difference, 1550, 1e-10);
        const auto edge = integrateEnthalpy(material, {350, 350, 1e-12});
        ASSERT_EQ(edge.status, EnthalpyStatus::ok);
        EXPECT_EQ(edge.difference, 0);
        EXPECT_EQ(edge.meanCapacity, 2);
    }

    TEST(Enthalpy, DistinguishesNumericalAndPhysicalFailures) {
        const auto function = compileFunction({"T", "2*T + 1", {}});
        const auto material = law(function);
        EXPECT_EQ(integrateEnthalpy(material, {300, 350, 0}).status, EnthalpyStatus::invalidInput);
        EXPECT_EQ(integrateEnthalpy(material, {300, 1100, 1e-8}).status, EnthalpyStatus::temperatureOutOfRange);
        EXPECT_EQ(integrateEnthalpy(material, {300, std::nextafter(300., 301.), 1e-8}).status,
                  EnthalpyStatus::precisionLimit);
        EXPECT_EQ(integrateEnthalpy(material, {300, 350, 1e-30}).status, EnthalpyStatus::quadratureLimit);
        const auto invalid = compileFunction({"T", "sqrt(T - 10)", {}});
        EXPECT_EQ(integrateEnthalpy(law(invalid), {2, 5, 1e-8}).status, EnthalpyStatus::expressionError);
        const auto negative = compileFunction({"T", "T - 10", {}});
        EXPECT_EQ(integrateEnthalpy(law(negative), {2, 5, 1e-8}).status, EnthalpyStatus::nonPositiveCapacity);
        EXPECT_EQ(integrateEnthalpy(law(function, std::numeric_limits<double>::max()), {2, 5, 1e-8}).status,
                  EnthalpyStatus::numericalRange);
    }

    TEST(Enthalpy, DeviceBatchMatchesHostAndKeepsPerPointStatus) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            GTEST_SKIP() << "CUDA unavailable";
        }
        const std::vector<expression::SegmentDefinition> segments{{3, 7, "5 + sin(T)"}};
        const ScalarFunction function("T", "2*T + 1", segments);
        const auto deviceFunction = function.upload();
        const auto hostFunction = compileFunction({"T", "2*T + 1", {{3, 7, "5 + sin(T)"}}});
        const std::array<HeatCapacityLaw, 4> laws{{
            {deviceFunction.view(), 2, 0, 1000},
            {deviceFunction.view(), 2, 0, 1000},
            {deviceFunction.view(), 2, 0, 1000},
            {deviceFunction.view(), 2, 0, 1000},
        }};
        const std::array<EnthalpyInput, 4> inputs{{{2, 8, 1e-9}, {8, 2, 1e-9}, {7, 7, 1e-9}, {2, 1001, 1e-9}}};
        CudaBuffer<HeatCapacityLaw> deviceLaws{std::span<const HeatCapacityLaw>(laws)};
        CudaBuffer<EnthalpyInput> deviceInputs{std::span<const EnthalpyInput>(inputs)};
        CudaBuffer<EnthalpyResult> deviceResults(inputs.size());
        operators::thermal::integrateEnthalpyBatch(deviceLaws.deviceData(), deviceInputs.deviceData(),
                                                   deviceResults.deviceData(), inputs.size());
        std::array<EnthalpyResult, inputs.size()> results{};
        deviceResults.copyToHost(results);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto expected = integrateEnthalpy(law(hostFunction, 2), inputs[i]);
            ASSERT_EQ(expected.status, i < 3 ? EnthalpyStatus::ok : EnthalpyStatus::temperatureOutOfRange);
            EXPECT_EQ(results[i].status, expected.status);
            EXPECT_NEAR(results[i].difference, expected.difference, 1e-10);
            EXPECT_NEAR(results[i].meanCapacity, expected.meanCapacity, 1e-11);
            EXPECT_LE(results[i].estimatedError, inputs[i].absoluteTolerance);
        }
        EXPECT_EQ(results[3].status, EnthalpyStatus::temperatureOutOfRange);
    }
} // namespace
