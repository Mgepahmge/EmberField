#include <Backend/Case/Picard.cuh>
#include <Core/Algorithms/Thermal/Picard.cuh>
#include <array>
#include <gtest/gtest.h>

namespace {
    using namespace emberfield;
    using namespace emberfield::problem;
    using namespace emberfield::systems;
    using namespace emberfield::thermal;

    constexpr std::array weights{1. / 6, 1. / 6, 1. / 6};
    constexpr std::array values{2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3, 1. / 6, 1. / 6, 1. / 6, 2. / 3};
    constexpr std::array gradients{-1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1., -1., -1., 1., 0., 0., 1.};
    constexpr IntegrationView triangle{3, 3, 2, 2, weights, values, gradients, {}, {}};
    constexpr std::array cells{CandidateCellInput{triangle, 0, 1.}};
    constexpr std::array<std::uint64_t, 2> dofs{0, 1};
    constexpr std::array prescribed{300., 400.};

    class PicardStepTest : public testing::Test {
    protected:
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
                GTEST_SKIP() << "CUDA unavailable";
            }
            const std::array stencils{assembly::DofList{0, 1, 2}};
            plan = assembly::buildAssemblyPlan(3, stencils);
            const std::vector<double> zeros(plan->columns().size());
            convection = Matrix(3, 3, plan->rowOffsets(), plan->columns(), zeros);
            linear.method_ = LinearMethod::Cg;
        }

        static std::array<double, 3> host(const Vector<double>& temperature) {
            std::array<double, 3> result{};
            temperature.copyToHost(result);
            return result;
        }

        std::shared_ptr<const assembly::AssemblyPlan> plan;
        Matrix convection;
        LinearOptions linear;
    };

    TEST_F(PicardStepTest, SolvesNonlinearSteadyStepWithProjectedConstraintsAndRelaxation) {
        const ScalarFunction k("T", "T/100");
        const std::array materials{CandidateMaterialInput{k}};
        const Vector<double> load(std::array{0., 0., 87.5});
        CandidateEvaluation evaluation(plan, cells, materials, convection, load, dofs, prescribed);
        const Vector<double> initial(std::array{325., 325., 300.});
        const auto result = solvePicardStep(evaluation, initial, dofs, prescribed, linear, {1e-9, 1e-8, 100, 0.8});
        ASSERT_EQ(result.report_.status_, PicardStatus::converged);
        ASSERT_TRUE(result.temperature_);
        EXPECT_GT(result.report_.iterations_, 1u);
        const auto actual = host(*result.temperature_);
        EXPECT_EQ(actual[0], prescribed[0]);
        EXPECT_EQ(actual[1], prescribed[1]);
        EXPECT_NEAR(actual[2], 350., 1e-6);
        EXPECT_EQ(host(initial), (std::array{325., 325., 300.}));
        EXPECT_NEAR(host(evaluation.residual())[2], 0., result.report_.threshold_);
        EXPECT_NEAR(host(evaluation.residual())[0], -262.5, 1e-5);

        const auto zero = solvePicardStep(evaluation, *result.temperature_, dofs, prescribed, linear, {0, 1e-6, 1, 1});
        EXPECT_EQ(zero.report_.status_, PicardStatus::converged);
        EXPECT_EQ(zero.report_.iterations_, 0u);
        EXPECT_FALSE(zero.report_.linear_);
    }

    TEST_F(PicardStepTest, SolvesTransientEnthalpyBalanceForBothCapacityRepresentations) {
        const ScalarFunction k("T", "T/100");
        const ScalarFunction cv("T", "2*T");
        const ScalarFunction cp("T", "T/2");
        const std::array representations{
            CandidateMaterialInput{k, {0, 1000}, &cv, {0, 1000}},
            CandidateMaterialInput{k, {0, 1000}, &cp, {0, 1000}, CapacityRepresentation::specific, 4}};
        const Vector<double> initial(std::array{300., 300., 300.});
        const double heating = (320. * 320. - 300. * 300.) / 12.;
        const Vector<double> load(std::array{heating, heating, heating});
        for (const auto& material : representations) {
            CandidateEvaluation evaluation(plan, cells, std::span(&material, 1), convection, load, {}, {},
                                           CandidateHistory{initial, 2});
            const auto result = solvePicardStep(evaluation, initial, {}, {}, linear, {1e-9, 1e-8, 50, 1});
            ASSERT_EQ(result.report_.status_, PicardStatus::converged);
            ASSERT_TRUE(result.temperature_);
            for (const auto t : host(*result.temperature_)) {
                EXPECT_NEAR(t, 320., 1e-6);
            }
            const auto check = *result.report_.residual_;
            EXPECT_LE(check.freeNorm_ + check.enthalpyPowerError_, result.report_.threshold_);
            EXPECT_GT(check.enthalpyPowerError_, 0);
            EXPECT_EQ(host(initial), (std::array{300., 300., 300.}));
        }
    }

    TEST_F(PicardStepTest, StopsWithoutPublishingTemperatureOnLimitStallOrCancellation) {
        const ScalarFunction k("T", "T/100");
        const std::array materials{CandidateMaterialInput{k}};
        const Vector<double> load(std::array{0., 0., 87.5});
        const Vector<double> initial(std::array{300., 400., 300.});
        CandidateEvaluation evaluation(plan, cells, materials, convection, load, dofs, prescribed);
        const auto limited = solvePicardStep(evaluation, initial, dofs, prescribed, linear, {0, 1e-8, 1, 0.5});
        EXPECT_EQ(limited.report_.status_, PicardStatus::iterationLimit);
        EXPECT_EQ(limited.report_.iterations_, 1u);
        EXPECT_FALSE(limited.temperature_);
        const auto stalled = solvePicardStep(evaluation, initial, dofs, prescribed, linear, {0, 1e-8, 2, 1e-30});
        EXPECT_EQ(stalled.report_.status_, PicardStatus::stalled);
        EXPECT_FALSE(stalled.temperature_);
        unsigned checks = 0;
        const auto cancelled =
            solvePicardStep(evaluation, initial, dofs, prescribed, linear, {}, [&] { return ++checks == 4; });
        EXPECT_EQ(cancelled.report_.status_, PicardStatus::cancelled);
        EXPECT_EQ(cancelled.report_.iterations_, 1u);
        EXPECT_FALSE(cancelled.temperature_);
        EXPECT_EQ(host(initial), (std::array{300., 400., 300.}));
    }

    TEST(PicardAlgorithm, UsesFixedThresholdAndRejectsFailedLinearRecheck) {
        std::vector<double> budgets;
        double linearLimit = 0;
        unsigned updates = 0;
        const emberfield::algorithms::thermal::PicardActions actions{
            [&](double budget) {
                budgets.push_back(budget);
                return CandidateResidual{updates ? 3. : 20., 0.};
            },
            [&](double limit) {
                linearLimit = limit;
                const double checked = updates ? 0.11 : 0.01;
                return std::tuple{SolveResult<double>{SolveStatus::Converged, 1, 0.01, 0.01}, std::optional{checked},
                                  0.1};
            },
            [&] {
                ++updates;
                return true;
            },
            {}};
        const auto report = emberfield::algorithms::thermal::runPicard(actions, 0.5, 0.1, 4, 2., 1.);
        EXPECT_EQ(report.status_, PicardStatus::linearFailure);
        EXPECT_EQ(report.iterations_, 2u);
        EXPECT_EQ(report.threshold_, 2.);
        EXPECT_DOUBLE_EQ(linearLimit, 0.2);
        ASSERT_EQ(budgets.size(), 2u);
        EXPECT_DOUBLE_EQ(budgets[0], 0.1);
        EXPECT_DOUBLE_EQ(budgets[1], 0.4);
        EXPECT_EQ(updates, 1u);
        EXPECT_EQ(report.checkedLinearResidual_, 0.11);
    }
} // namespace
