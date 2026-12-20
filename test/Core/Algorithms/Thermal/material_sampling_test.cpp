#include <Backend/Expression/ScalarFunction.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <Core/Algorithms/Thermal/MaterialSampling.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>
#include <array>
#include <gtest/gtest.h>
#include <limits>

namespace {
    using namespace emberfield;
    using namespace emberfield::thermal;
    using algorithms::thermal::interpolateMaterialTemperatures;
    using algorithms::thermal::sampleMaterialPoints;

    constexpr TemperatureSample triangle{{2, 0, 1}, {0.25, 0.25, 0.5}, 3};
    constexpr TemperatureSample tetrahedron{{0, 1, 2, 3}, {0.25, 0.25, 0.25, 0.25}, 4};
    constexpr std::array nodes{280., 300., 320., 340.};
    constexpr std::array heatedNodes{300., 320., 340., 360.};

    expression::ProgramView view(const expression::PreparedFunction& prepared) {
        const auto& program = prepared.program();
        return {program.instructions.data(), program.segments.data(), program.segments.size(), program.fallback};
    }

    TEST(MaterialSampling, SteadyEvaluatesSegmentedConductivityAtEachP1IntegrationPoint) {
        const auto k = expression::compileFunction({"T", "T/10", {{300, 310, "2 + T/100"}}});
        const std::array points{triangle, tetrahedron, TemperatureSample{{3}, {1}, 1}};
        const std::array<std::size_t, 3> materials{};
        const std::array<MaterialSamplingLaw, 1> laws{{{{view(k), 273, 400}, {}, CapacityRepresentation::volumetric}}};
        std::array<PointTemperature, 3> temperatures{};
        std::array<MaterialPointSample, 3> results{};
        interpolateMaterialTemperatures(points, nodes, temperatures);
        sampleMaterialPoints(laws, materials, temperatures, {}, 0, results);
        for (const auto& result : results) {
            ASSERT_EQ(result.failedField_, MaterialSampleField::none);
        }
        EXPECT_DOUBLE_EQ(results[0].temperature_, 300);
        EXPECT_DOUBLE_EQ(results[0].conductivity_, 5);
        EXPECT_DOUBLE_EQ(results[1].temperature_, 310);
        EXPECT_DOUBLE_EQ(results[1].conductivity_, 31);
        EXPECT_DOUBLE_EQ(results[2].conductivity_, 34);
        EXPECT_EQ(results[0].enthalpy_.difference, 0);
    }

    TEST(MaterialSampling, TransientVolumetricHeatCapacityReusesHistoryAcrossCandidates) {
        const auto k = expression::compileFunction({"T", "1 + T/100", {}});
        const auto cv = expression::compileFunction({"T", "2*T", {}});
        const std::array<MaterialSamplingLaw, 1> laws{
            {{{view(k), 273, 400}, {view(cv), 1, 273, 400}, CapacityRepresentation::volumetric}}};
        const std::array points{triangle};
        const std::array<std::size_t, 1> materials{};
        std::array<PointTemperature, 1> previous{}, candidate{};
        std::array<MaterialPointSample, 1> results{};
        interpolateMaterialTemperatures(points, nodes, previous);
        interpolateMaterialTemperatures(points, heatedNodes, candidate);
        sampleMaterialPoints(laws, materials, candidate, previous, 1e-8, results);
        ASSERT_EQ(results[0].failedField_, MaterialSampleField::none);
        EXPECT_NEAR(results[0].conductivity_, 4.2, 1e-13);
        EXPECT_NEAR(results[0].enthalpy_.meanCapacity, 620, 1e-10);
        EXPECT_NEAR(results[0].enthalpy_.difference, 320 * 320 - 300 * 300, 1e-9);
        EXPECT_LE(results[0].enthalpy_.estimatedError, 1e-8);

        const std::array cooledNodes{270., 290., 310., 330.};
        interpolateMaterialTemperatures(points, cooledNodes, candidate);
        sampleMaterialPoints(laws, materials, candidate, previous, 1e-8, results);
        ASSERT_EQ(results[0].failedField_, MaterialSampleField::none);
        EXPECT_DOUBLE_EQ(previous[0].value_, 300);
        EXPECT_NEAR(results[0].enthalpy_.meanCapacity, 590, 1e-10);
        EXPECT_NEAR(results[0].enthalpy_.difference, 290 * 290 - 300 * 300, 1e-9);
    }

    TEST(MaterialSampling, TransientSpecificHeatUsesDensityAcrossExplicitAndDefaultSegments) {
        const auto k = expression::compileFunction({"T", "12", {}});
        const auto cp = expression::compileFunction({"T", "2", {{300, 315, "T - 296"}}});
        const std::array<MaterialSamplingLaw, 1> laws{
            {{{view(k), 273, 400}, {view(cp), 3, 273, 400}, CapacityRepresentation::specific}}};
        const std::array<std::size_t, 2> materials{};
        const std::array<PointTemperature, 2> candidate{
            {{320, PointTemperatureStatus::ok}, {315, PointTemperatureStatus::ok}}};
        const std::array<PointTemperature, 2> previous{
            {{290, PointTemperatureStatus::ok}, {315, PointTemperatureStatus::ok}}};
        std::array<MaterialPointSample, 2> results{};
        sampleMaterialPoints(laws, materials, candidate, previous, 1e-8, results);
        ASSERT_EQ(results[0].failedField_, MaterialSampleField::none);
        ASSERT_EQ(results[1].failedField_, MaterialSampleField::none);
        const double expected = 3 * (10 * 2 + 15 * (4 + 19) / 2.0 + 5 * 2);
        EXPECT_NEAR(results[0].enthalpy_.difference, expected, 1e-10);
        EXPECT_NEAR(results[0].enthalpy_.meanCapacity, expected / 30, 1e-11);
        EXPECT_EQ(results[1].enthalpy_.difference, 0);
        EXPECT_EQ(results[1].enthalpy_.meanCapacity, 6);
    }

    TEST(MaterialSampling, ReportsPointAndFieldFailuresWithoutDiscardingOtherPoints) {
        const auto k = expression::compileFunction({"T", "sqrt(T - 300)", {}});
        const auto cv = expression::compileFunction({"T", "T - 350", {}});
        const std::array<MaterialSamplingLaw, 2> laws{
            {{{view(k), 273, 400}, {view(cv), 1, 273, 400}, CapacityRepresentation::volumetric},
             {{view(k), 273, 400}, {view(cv), 3, 273, 400}, CapacityRepresentation::specific}}};
        const auto ok = PointTemperatureStatus::ok;
        const std::array<PointTemperature, 8> candidate{{{310, ok},
                                                         {310, ok},
                                                         {290, ok},
                                                         {300, ok},
                                                         {401, ok},
                                                         {360, ok},
                                                         {310, ok},
                                                         {0, PointTemperatureStatus::invalidStencil}}};
        const std::array<PointTemperature, 8> previous{{{310, ok},
                                                        {310, ok},
                                                        {310, ok},
                                                        {310, ok},
                                                        {310, ok},
                                                        {360, ok},
                                                        {0, PointTemperatureStatus::nonFinite},
                                                        {310, ok}}};
        const std::array<std::size_t, 8> materials{0, 1, 0, 0, 0, 0, 0, 0};
        std::array<MaterialPointSample, 8> results{};
        EXPECT_THROW(sampleMaterialPoints(laws, std::span(materials).first(1), candidate, previous, 1e-10, results),
                     std::invalid_argument);
        sampleMaterialPoints(laws, materials, candidate, previous, 1e-10, results);
        EXPECT_EQ(results[0].failedField_, MaterialSampleField::volumetricHeatCapacity);
        EXPECT_EQ(results[1].failedField_, MaterialSampleField::specificHeat);
        EXPECT_EQ(results[1].enthalpy_.status, EnthalpyStatus::nonPositiveCapacity);
        EXPECT_EQ(results[1].enthalpy_.lower, 310);
        EXPECT_EQ(results[2].conductivityStatus_, ConductivitySampleStatus::expressionError);
        EXPECT_EQ(results[3].conductivityStatus_, ConductivitySampleStatus::nonPositive);
        EXPECT_EQ(results[4].conductivityStatus_, ConductivitySampleStatus::temperatureOutOfRange);
        EXPECT_EQ(results[5].failedField_, MaterialSampleField::none);
        EXPECT_EQ(results[6].failedField_, MaterialSampleField::previousTemperature);
        EXPECT_EQ(results[6].temperatureStatus_, PointTemperatureStatus::nonFinite);
        EXPECT_EQ(results[7].failedField_, MaterialSampleField::candidateTemperature);
        EXPECT_EQ(results[7].temperatureStatus_, PointTemperatureStatus::invalidStencil);
    }

    TEST(MaterialSampling, InterpolationChecksShapeValuesAndNodeBounds) {
        const std::array points{TemperatureSample{{4}, {1}, 1}, TemperatureSample{{0, 2}, {0.2, 0.2}, 2},
                                TemperatureSample{{0}, {1}, 1}, TemperatureSample{{1}, {1}, 1}};
        const std::array badNodes{310., std::numeric_limits<double>::infinity(), 320.};
        std::array<PointTemperature, 4> values{};
        EXPECT_THROW(interpolateMaterialTemperatures(points, badNodes, std::span(values).first(3)),
                     std::invalid_argument);
        interpolateMaterialTemperatures(points, badNodes, values);
        EXPECT_EQ(values[0].status_, PointTemperatureStatus::invalidStencil);
        EXPECT_EQ(values[1].status_, PointTemperatureStatus::invalidStencil);
        EXPECT_EQ(values[2].status_, PointTemperatureStatus::ok);
        EXPECT_EQ(values[3].status_, PointTemperatureStatus::nonFinite);
    }

    TEST(MaterialSampling, CudaSamplesAllThreeMaterialFieldsAndPreservesPointDiagnostics) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            GTEST_SKIP() << "CUDA unavailable";
        }
        const ScalarFunction k("T", "2 + T/100");
        const ScalarFunction cv("T", "2*T");
        const ScalarFunction cp("T", "2 + sin(T/100)");
        const auto deviceK = k.upload();
        const auto deviceCv = cv.upload();
        const auto deviceCp = cp.upload();
        const std::array deviceLawViews{
            MaterialSamplingLaw{
                {deviceK.view(), 273, 400}, {deviceCv.view(), 1, 273, 400}, CapacityRepresentation::volumetric},
            MaterialSamplingLaw{
                {deviceK.view(), 273, 400}, {deviceCp.view(), 5, 273, 400}, CapacityRepresentation::specific}};
        const std::array points{triangle, tetrahedron, triangle};
        const std::array<std::size_t, 3> materials{0, 1, 2};
        CudaBuffer<TemperatureSample> devicePoints{std::span<const TemperatureSample>(points)};
        CudaBuffer<double> deviceNodes{std::span<const double>(nodes)};
        CudaBuffer<double> deviceHeated{std::span<const double>(heatedNodes)};
        CudaBuffer<std::size_t> deviceMaterials{std::span<const std::size_t>(materials)};
        CudaBuffer<MaterialSamplingLaw> deviceLaws{std::span<const MaterialSamplingLaw>(deviceLawViews)};
        CudaBuffer<PointTemperature> devicePrevious(points.size()), deviceCandidate(points.size());
        CudaBuffer<MaterialPointSample> deviceResults(points.size());
        operators::thermal::interpolateMaterialTemperaturesBatch(devicePoints.deviceData(), deviceNodes.deviceData(),
                                                                 nodes.size(), devicePrevious.deviceData(),
                                                                 points.size());
        operators::thermal::interpolateMaterialTemperaturesBatch(devicePoints.deviceData(), deviceHeated.deviceData(),
                                                                 heatedNodes.size(), deviceCandidate.deviceData(),
                                                                 points.size());
        operators::thermal::sampleMaterialPointsBatch(
            deviceLaws.deviceData(), deviceLawViews.size(), deviceMaterials.deviceData(), deviceCandidate.deviceData(),
            devicePrevious.deviceData(), 1e-8, deviceResults.deviceData(), points.size());

        std::array<MaterialPointSample, points.size()> results{};
        deviceResults.copyToHost(results);
        const auto hostK = expression::compileFunction({"T", "2 + T/100", {}});
        const auto hostCv = expression::compileFunction({"T", "2*T", {}});
        const auto hostCp = expression::compileFunction({"T", "2 + sin(T/100)", {}});
        const std::array hostLaws{
            MaterialSamplingLaw{
                {view(hostK), 273, 400}, {view(hostCv), 1, 273, 400}, CapacityRepresentation::volumetric},
            MaterialSamplingLaw{
                {view(hostK), 273, 400}, {view(hostCp), 5, 273, 400}, CapacityRepresentation::specific}};
        std::array<PointTemperature, points.size()> previous{}, candidate{};
        std::array<MaterialPointSample, points.size()> expected{};
        interpolateMaterialTemperatures(points, nodes, previous);
        interpolateMaterialTemperatures(points, heatedNodes, candidate);
        sampleMaterialPoints(hostLaws, materials, candidate, previous, 1e-8, expected);
        for (std::size_t i = 0; i < 2; ++i) {
            ASSERT_EQ(expected[i].failedField_, MaterialSampleField::none);
            ASSERT_EQ(results[i].failedField_, MaterialSampleField::none);
            EXPECT_DOUBLE_EQ(results[i].temperature_, expected[i].temperature_);
            EXPECT_NEAR(results[i].conductivity_, expected[i].conductivity_, 1e-13);
            EXPECT_NEAR(results[i].enthalpy_.difference, expected[i].enthalpy_.difference, 1e-10);
            EXPECT_NEAR(results[i].enthalpy_.meanCapacity, expected[i].enthalpy_.meanCapacity, 1e-11);
            EXPECT_LE(results[i].enthalpy_.estimatedError, 1e-8);
        }
        EXPECT_EQ(results[2].failedField_, MaterialSampleField::material);

        operators::thermal::sampleMaterialPointsBatch(deviceLaws.deviceData(), deviceLawViews.size(),
                                                      deviceMaterials.deviceData(), deviceCandidate.deviceData(),
                                                      nullptr, 0, deviceResults.deviceData(), points.size());
        deviceResults.copyToHost(results);
        EXPECT_EQ(results[0].failedField_, MaterialSampleField::none);
        EXPECT_NEAR(results[0].conductivity_, 5.2, 1e-13);
        EXPECT_EQ(results[0].enthalpy_.difference, 0);
    }
} // namespace
