#include <Backend/Expression/ScalarFunction.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <Core/Algorithms/Thermal/ElementIntegration.cuh>
#include <Core/Algorithms/Thermal/MaterialSampling.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <Core/Operators/Thermal/MaterialSampling.cuh>
#include <algorithm>
#include <array>
#include <concepts>
#include <gtest/gtest.h>
#include <limits>

namespace {
    using namespace emberfield;
    using namespace emberfield::thermal;

    constexpr std::array weights{1. / 6, 1. / 6, 1. / 6};
    constexpr std::array values{2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3};
    constexpr std::array gradients{-1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1.};
    constexpr IntegrationView triangle{3, 3, 2, 2, weights, values, gradients, {}, {}};
    constexpr double thickness = 0.6;
    constexpr auto ok = PointTemperatureStatus::ok;
    constexpr std::array<PointTemperature, 3> candidate{{{290, ok}, {300, ok}, {310, ok}}};
    constexpr std::array<PointTemperature, 3> previous{{{310, ok}, {320, ok}, {330, ok}}};

    expression::ProgramView view(const expression::PreparedFunction& function) {
        const auto& program = function.program();
        return {program.instructions.data(), program.segments.data(), program.segments.size(), program.fallback};
    }

    void checkTriangle(std::span<const double> conductivity, std::span<const double> capacity,
                       std::span<const double> storage) {
        constexpr std::array expectedK{18., -9., -9., -9., 9., 0., -9., 0., 9.};
        constexpr std::array expectedM{16 * 600 + 1260, 4 * 1220 + 640, 4 * 1240 + 620, 4 * 1220 + 640, 16 * 620 + 1240,
                                       4 * 1260 + 600,  4 * 1240 + 620, 4 * 1260 + 600, 16 * 640 + 1220};
        for (std::size_t i = 0; i < expectedK.size(); ++i) {
            EXPECT_NEAR(conductivity[i], expectedK[i], 1e-12);
            EXPECT_NEAR(capacity[i], expectedM[i] / 360., 1e-11);
        }
        EXPECT_NEAR(storage[0], -(4 * 12000. + 12400 + 12800) / 60, 1e-10);
        EXPECT_NEAR(storage[1], -(12000. + 4 * 12400 + 12800) / 60, 1e-10);
        EXPECT_NEAR(storage[2], -(12000. + 12400 + 4 * 12800) / 60, 1e-10);
    }

    TEST(MaterialElement, IntegratesNonuniformConductivityAndEquivalentHeatCapacityLaws) {
        const auto k = expression::compileFunction({"T", "T/10", {}});
        const auto cv = expression::compileFunction({"T", "2*T", {}});
        const auto cp = expression::compileFunction({"T", "T/2", {}});
        const std::array laws{
            MaterialSamplingLaw{{view(k), 273, 500}, {view(cv), 1, 273, 500}, CapacityRepresentation::volumetric},
            MaterialSamplingLaw{{view(k), 273, 500}, {view(cp), 4, 273, 500}, CapacityRepresentation::specific}};
        for (std::size_t material = 0; material < laws.size(); ++material) {
            const std::array materials{material, material, material};
            std::array<MaterialPointSample, 3> samples{};
            algorithms::thermal::sampleMaterialPoints(laws, materials, candidate, previous, 1e-8, samples);
            std::array<double, 9> conductivity{}, capacity{};
            std::array<double, 3> storage{};
            const auto status = algorithms::thermal::integrateMaterialElement(triangle, samples, thickness,
                                                                              conductivity, capacity, storage);
            ASSERT_EQ(status.code_, MaterialElementCode::ok);
            const double expectedError = thickness * weights[0] *
                (samples[0].enthalpy_.estimatedError + samples[1].enthalpy_.estimatedError +
                 samples[2].enthalpy_.estimatedError);
            EXPECT_GT(status.enthalpyError_, 0);
            EXPECT_NEAR(status.enthalpyError_, expectedError, 1e-20);
            checkTriangle(conductivity, capacity, storage);
        }
    }

    TEST(MaterialElement, SteadyReadsOnlyConductivityAndValidatesShape) {
        std::array<MaterialPointSample, 3> samples{};
        samples[0].conductivity_ = 29;
        samples[1].conductivity_ = 30;
        samples[2].conductivity_ = 31;
        for (auto& sample : samples) {
            sample.enthalpy_.status = EnthalpyStatus::invalidInput;
        }
        auto conductionOnly = triangle;
        conductionOnly.values_ = {};
        std::array<double, 9> conductivity{};
        std::array<double, 3> storage{};
        EXPECT_THROW(static_cast<void>(algorithms::thermal::integrateMaterialElement(triangle, samples, thickness,
                                                                                     conductivity, {}, storage)),
                     std::invalid_argument);
        const auto status =
            algorithms::thermal::integrateMaterialElement(conductionOnly, samples, thickness, conductivity);
        ASSERT_EQ(status.code_, MaterialElementCode::ok);
        EXPECT_NEAR(conductivity[0], 18, 1e-12);
        EXPECT_NEAR(conductivity[1], -9, 1e-12);
    }

    TEST(MaterialElement, FailedSampleOrIntegralKeepsAllOutputs) {
        std::array<MaterialPointSample, 3> samples{};
        for (auto& sample : samples) {
            sample.conductivity_ = 1;
            sample.enthalpy_.meanCapacity = 2;
        }
        samples[1].failedField_ = MaterialSampleField::specificHeat;
        std::array<double, 9> conductivity{}, capacity{};
        std::array<double, 3> storage{};
        conductivity.fill(42);
        capacity.fill(42);
        storage.fill(42);
        const auto status = algorithms::thermal::integrateMaterialElement(triangle, samples, thickness, conductivity,
                                                                          capacity, storage);
        EXPECT_EQ(status.code_, MaterialElementCode::invalidSample);
        EXPECT_EQ(status.point_, 1u);
        samples[1].failedField_ = MaterialSampleField::none;
        for (auto& sample : samples) {
            sample.enthalpy_.difference = std::numeric_limits<double>::max();
        }
        const auto overflow =
            algorithms::thermal::integrateMaterialElement(triangle, samples, 100., conductivity, capacity, storage);
        EXPECT_EQ(overflow.code_, MaterialElementCode::numericalOverflow);
        EXPECT_TRUE(std::ranges::all_of(conductivity, [](double x) { return x == 42; }));
        EXPECT_TRUE(std::ranges::all_of(capacity, [](double x) { return x == 42; }));
        EXPECT_TRUE(std::ranges::all_of(storage, [](double x) { return x == 42; }));
    }

    TEST(MaterialElement, CudaConsumesDeviceSamplesAndPreservesFailedCellOutputs) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            GTEST_SKIP() << "CUDA unavailable";
        }
        const ScalarFunction k("T", "T/10");
        const ScalarFunction cv("T", "2*T");
        const ScalarFunction cp("T", "T/2");
        const auto deviceK = k.upload();
        const auto deviceCv = cv.upload();
        const auto deviceCp = cp.upload();
        const std::array laws{
            MaterialSamplingLaw{
                {deviceK.view(), 273, 500}, {deviceCv.view(), 1, 273, 500}, CapacityRepresentation::volumetric},
            MaterialSamplingLaw{
                {deviceK.view(), 273, 500}, {deviceCp.view(), 4, 273, 500}, CapacityRepresentation::specific}};
        const auto repeat = []<std::copyable T, std::size_t N>(const std::array<T, N>& source)
            requires std::default_initializable<T>
        {
            std::array<T, 3 * N> target{};
            for (std::size_t i = 0; i < 3; ++i) {
                std::ranges::copy(source, target.begin() + i * N);
            }
            return target;
        };
        const auto candidates = repeat(candidate);
        const auto histories = repeat(previous);
        const std::array<std::size_t, 9> materials{0, 0, 0, 1, 1, 1, 0, 2, 0};
        CudaBuffer<MaterialSamplingLaw> deviceLaws{std::span<const MaterialSamplingLaw>(laws)};
        CudaBuffer<PointTemperature> deviceCandidate{std::span<const PointTemperature>(candidates)};
        CudaBuffer<PointTemperature> devicePrevious{std::span<const PointTemperature>(histories)};
        CudaBuffer<std::size_t> deviceMaterials{std::span<const std::size_t>(materials)};
        CudaBuffer<MaterialPointSample> deviceSamples(materials.size());
        operators::thermal::sampleMaterialPointsBatch(
            deviceLaws.deviceData(), laws.size(), deviceMaterials.deviceData(), deviceCandidate.deviceData(),
            devicePrevious.deviceData(), 1e-8, deviceSamples.deviceData(), materials.size());

        const auto batchWeights = repeat(weights);
        const auto batchValues = repeat(values);
        const auto batchGradients = repeat(gradients);
        const std::array scales{thickness, thickness, thickness};
        CudaBuffer<double> deviceWeights{std::span<const double>(batchWeights)};
        CudaBuffer<double> deviceValues{std::span<const double>(batchValues)};
        CudaBuffer<double> deviceGradients{std::span<const double>(batchGradients)};
        CudaBuffer<double> deviceScales{std::span<const double>(scales)};
        std::array<double, 27> conductivity{}, capacity{};
        std::array<double, 9> storage{};
        conductivity.fill(42);
        capacity.fill(42);
        storage.fill(42);
        CudaBuffer<double> deviceConductivity{std::span<const double>(conductivity)};
        CudaBuffer<double> deviceCapacity{std::span<const double>(capacity)};
        CudaBuffer<double> deviceStorage{std::span<const double>(storage)};
        CudaBuffer<MaterialElementStatus> deviceStatus(scales.size());
        MaterialElementBatchView batch{scales.size(),
                                       3,
                                       3,
                                       2,
                                       2,
                                       deviceWeights.deviceData(),
                                       deviceValues.deviceData(),
                                       deviceGradients.deviceData(),
                                       deviceScales.deviceData(),
                                       deviceSamples.deviceData()};
        const MaterialElementBatchOutput output{deviceConductivity.deviceData(), deviceCapacity.deviceData(),
                                                deviceStorage.deviceData(), deviceStatus.deviceData()};
        operators::element::integrateMaterialElementsBatch(batch, output);
        std::array<MaterialElementStatus, scales.size()> status{};
        deviceStatus.copyToHost(status);
        deviceConductivity.copyToHost(conductivity);
        deviceCapacity.copyToHost(capacity);
        deviceStorage.copyToHost(storage);
        ASSERT_EQ(status[0].code_, MaterialElementCode::ok);
        ASSERT_EQ(status[1].code_, MaterialElementCode::ok);
        EXPECT_GT(status[0].enthalpyError_, 0);
        EXPECT_NEAR(status[0].enthalpyError_, status[1].enthalpyError_, 1e-20);
        EXPECT_EQ(status[2].code_, MaterialElementCode::invalidSample);
        EXPECT_EQ(status[2].point_, 1u);
        checkTriangle(conductivity, capacity, storage);
        checkTriangle(std::span(conductivity).subspan(9, 9), std::span(capacity).subspan(9, 9),
                      std::span(storage).subspan(3, 3));
        EXPECT_TRUE(std::ranges::all_of(std::span(conductivity).last(9), [](double x) { return x == 42; }));
        EXPECT_TRUE(std::ranges::all_of(std::span(capacity).last(9), [](double x) { return x == 42; }));
        EXPECT_TRUE(std::ranges::all_of(std::span(storage).last(3), [](double x) { return x == 42; }));

        batch.values_ = nullptr;
        operators::element::integrateMaterialElementsBatch(
            batch, {deviceConductivity.deviceData(), nullptr, nullptr, deviceStatus.deviceData()});
        deviceStatus.copyToHost(status);
        deviceConductivity.copyToHost(conductivity);
        EXPECT_EQ(status[0].code_, MaterialElementCode::ok);
        EXPECT_NEAR(conductivity[0], 18, 1e-12);
        EXPECT_EQ(status[1].code_, MaterialElementCode::ok);
        EXPECT_EQ(status[2].code_, MaterialElementCode::invalidSample);
    }
} // namespace
