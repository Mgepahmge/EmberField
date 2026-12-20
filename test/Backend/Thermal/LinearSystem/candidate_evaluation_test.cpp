#include <Backend/Thermal/LinearSystem/CandidateEvaluation.cuh>
#include <array>
#include <gtest/gtest.h>

namespace {
    using namespace emberfield;
    using namespace emberfield::systems;
    using namespace emberfield::thermal;

    constexpr std::array weights{1. / 6, 1. / 6, 1. / 6};
    constexpr std::array values{2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3};
    constexpr std::array gradients{-1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1.};
    constexpr IntegrationView triangle{3, 3, 2, 2, weights, values, gradients, {}, {}};

    class CandidateEvaluationTest : public testing::Test {
    protected:
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
                GTEST_SKIP() << "CUDA unavailable";
            }
            const std::array stencils{assembly::DofList{0, 1, 2}, assembly::DofList{1, 2, 3}};
            plan = assembly::buildAssemblyPlan(4, stencils);
            const std::vector<double> zeros(plan->columns().size());
            convection = Matrix(4, 4, plan->rowOffsets(), plan->columns(), zeros);
            load = Vector<double>(std::array{0., 0., 0., 0.});
        }

        std::shared_ptr<const assembly::AssemblyPlan> plan;
        Matrix convection;
        Vector<double> load;
    };

    TEST_F(CandidateEvaluationTest, ReusesDeviceBatchesAndUpdatesSteadyContributions) {
        const ScalarFunction k("T", "T/100");
        const std::array materials{CandidateMaterialInput{k}};
        const std::array cells{CandidateCellInput{triangle, 0, 1}, CandidateCellInput{triangle, 0, 2}};
        const std::array<std::uint64_t, 1> dofs{0};
        const std::array prescribed{300.};
        CandidateEvaluation evaluator(plan, cells, materials, convection, load, dofs, prescribed, {}, 1);
        EXPECT_EQ(evaluator.batchCount(), 2);
        EXPECT_DOUBLE_EQ(evaluator.volume(), 1.5);

        const Vector<double> first(std::array{300., 306., 312., 318.});
        const auto result = evaluator.evaluate(first);
        EXPECT_EQ(result.enthalpyPowerError_, 0);
        std::array<double, 4> residual{};
        evaluator.residual().copyToHost(residual);
        constexpr std::array expected{-27.54, 9.18 - 56.16, 18.36 + 18.72, 37.44};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(residual[i], expected[i], 1e-10);
        }
        const auto address = evaluator.samples(1).samples_.deviceData();
        const auto frozen = evaluator.buildFrozenSystem();
        std::array<double, 4> frozenRhs{};
        frozen.rhs().copyToHost(frozenRhs);
        EXPECT_NEAR(frozenRhs[1], 459., 1e-11);

        const Vector<double> second(std::array{300., 312., 324., 336.});
        static_cast<void>(evaluator.evaluate(second));
        evaluator.residual().copyToHost(residual);
        constexpr std::array updated{-56.16, 18.72 - 116.64, 37.44 + 38.88, 77.76};
        for (std::size_t i = 0; i < updated.size(); ++i) {
            EXPECT_NEAR(residual[i], updated[i], 1e-10);
        }
        const auto batch = evaluator.samples(1);
        EXPECT_EQ(batch.firstCell_, 1u);
        EXPECT_EQ(batch.pointsPerCell_, 3u);
        EXPECT_EQ(batch.samples_.deviceData(), address);
        std::array<MaterialPointSample, 3> points{};
        batch.samples_.copyToHost(points);
        EXPECT_NEAR(points[0].temperature_, 318., 1e-11);
        frozen.rhs().copyToHost(frozenRhs);
        EXPECT_NEAR(frozenRhs[1], 459., 1e-11);
    }

    TEST_F(CandidateEvaluationTest, TransientKeepsHistoricalTemperatureAndAcceptsBothCapacityForms) {
        Vector<double> history(std::array{300., 300., 300., 300.});
        std::unique_ptr<CandidateEvaluation> evaluator;
        {
            const ScalarFunction k("T", "T/100");
            const ScalarFunction cv("T", "2*T");
            const ScalarFunction cp("T", "T/2");
            const std::array materials{
                CandidateMaterialInput{k, {0, 1000}, &cv, {0, 1000}},
                CandidateMaterialInput{k, {0, 1000}, &cp, {0, 1000}, CapacityRepresentation::specific, 4}};
            const std::array cells{CandidateCellInput{triangle, 0, 1}, CandidateCellInput{triangle, 1, 1}};
            evaluator = std::make_unique<CandidateEvaluation>(plan, cells, materials, convection, load,
                                                              std::span<const std::uint64_t>{},
                                                              std::span<const double>{}, CandidateHistory{history, 2});
        }
        history.copyFromHost(std::array{700., 700., 700., 700.});
        EXPECT_EQ(evaluator->batchCount(), 1);
        for (const auto t : {320., 290.}) {
            const Vector<double> candidate(std::array{t, t, t, t});
            const auto result = evaluator->evaluate(candidate, 1e-8);
            const auto difference = t * t - 300. * 300.;
            EXPECT_GT(result.enthalpyPowerError_, 0);
            EXPECT_LE(result.enthalpyPowerError_, 0.5e-8);
            constexpr std::array weightsPerNode{1., 2., 2., 1.};
            std::array<double, 4> residual{};
            evaluator->residual().copyToHost(residual);
            for (std::size_t i = 0; i < residual.size(); ++i) {
                EXPECT_NEAR(residual[i], weightsPerNode[i] * difference / 12., 1e-9);
            }
            std::array<MaterialPointSample, 6> samples{};
            evaluator->samples(0).samples_.copyToHost(samples);
            for (const auto& sample : samples) {
                EXPECT_EQ(sample.failedField_, MaterialSampleField::none);
                EXPECT_NEAR(sample.conductivity_, t / 100, 1e-12);
                EXPECT_NEAR(sample.enthalpy_.meanCapacity, t + 300, 1e-11);
                EXPECT_NEAR(sample.enthalpy_.difference, difference, 1e-9);
            }
            std::array<double, 4> rhs{};
            evaluator->buildFrozenSystem().rhs().copyToHost(rhs);
            EXPECT_NEAR(rhs[0], (t + 300) * 300 / 12, 1e-8);
        }
    }

    TEST_F(CandidateEvaluationTest, InvalidatesRejectedCandidateAndSupportsRetry) {
        const ScalarFunction k("T", "T/100");
        const std::array materials{CandidateMaterialInput{k, {250, 350}}, CandidateMaterialInput{k, {250, 320}}};
        const std::array cells{CandidateCellInput{triangle, 0, 1}, CandidateCellInput{triangle, 1, 1}};
        CandidateEvaluation evaluator(plan, cells, materials, convection, load, {}, {}, {}, 1);
        const Vector<double> good(std::array{300., 300., 300., 300.});
        const Vector<double> bad(std::array{330., 330., 330., 330.});
        static_cast<void>(evaluator.evaluate(good));
        try {
            static_cast<void>(evaluator.evaluate(bad));
            FAIL() << "Expected invalid material sample";
        }
        catch (const CandidateAssemblyError& error) {
            EXPECT_EQ(error.cell(), 1u);
            EXPECT_EQ(error.status().point_, 0u);
            EXPECT_EQ(error.status().code_, MaterialElementCode::invalidSample);
        }
        EXPECT_THROW(static_cast<void>(evaluator.samples(0)), std::logic_error);
        EXPECT_THROW(static_cast<void>(evaluator.residual()), std::logic_error);
        EXPECT_THROW(static_cast<void>(evaluator.buildFrozenSystem()), std::logic_error);
        EXPECT_NEAR(evaluator.evaluate(good).freeNorm_, 0, 1e-11);
        EXPECT_THROW(static_cast<void>(evaluator.samples(2)), std::out_of_range);
    }
} // namespace
