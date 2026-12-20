
#include <Backend/Case/Session.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <Core/Algorithms/FEM/ReferenceElement.cuh>
#include <Core/Algorithms/Thermal/TimeAdvance.cuh>
#include <gtest/gtest.h>
#include <support/CaseFixture.cuh>
using namespace emberfield;
using namespace emberfield::problem;

namespace {


    std::shared_ptr<const PreparedThermalCase> prepared(bool transient) {
        auto definition = casefixture::definition();
        definition.linearSolver_.relativeTolerance_ = 1e-12;
        auto data = casefixture::meshData();
        data.elements_[0].physicalTags_ = std::vector<std::int64_t>{11};
        if (transient) {
            casefixture::makeTransient(definition);
            definition.time_ = TimeOptions{0, .2, .1, 4};
        }
        auto result = prepareCase(definition, std::make_shared<const mesh::Mesh>(std::move(data)));
        if (!result.prepared_) {
            std::string message = "memory fixture preparation failed";
            for (const auto& stage : result.diagnostics_) {
                for (const auto& entry : stage.diagnostics_.entries()) {
                    message += "\n" + stage.stage_ + ":" + entry.code_ + ":" + entry.message_;
                }
            }
            throw std::logic_error(message);
        }
        return result.prepared_;
    }

    class MemorySession : public testing::Test {
        void SetUp() override {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || !count) {
                GTEST_SKIP() << "CUDA unavailable";
            }
        }
    };

    TEST_F(MemorySession, SteadyRejectsOutOfOrderCallsAndCommitsOnce) {
        CaseSession session(prepared(false));
        EXPECT_THROW(session.beginStep(), std::logic_error);
        session.assemble();
        EXPECT_THROW(session.assemble(), std::logic_error);
        ASSERT_TRUE(session.beginStep());
        EXPECT_THROW(session.beginStep(), std::logic_error);
        EXPECT_THROW(session.setupSolve(), std::logic_error);
        EXPECT_THROW(session.solve(), std::logic_error);
        EXPECT_THROW(session.check(), std::logic_error);
        EXPECT_THROW(session.fields(false), std::logic_error);
        EXPECT_THROW(session.commitStep(), std::logic_error);
        session.buildSystem();
        session.setupSolve();
        ASSERT_EQ(session.solve().status_, SolveStatus::Converged);
        const auto [residual, tolerance] = session.check();
        ASSERT_LE(residual, tolerance);
        EXPECT_THROW(session.commitStep(), std::logic_error);
        const auto fields = session.fields(false);
        EXPECT_NEAR(fields.minimumK_, 300, 1e-9);
        EXPECT_NEAR(fields.maximumK_, 300, 1e-9);
        session.commitStep();
        EXPECT_FALSE(session.beginStep());
        EXPECT_THROW(session.commitStep(), std::logic_error);
    }

    TEST_F(MemorySession, ConsumerFailureKeepsTransientHistoryUncommitted) {
        CaseSession session(prepared(true));
        session.assemble();
        ASSERT_EQ(session.plannedSteps(), 2);
        const auto initial = session.fields(false, true);
        EXPECT_NEAR(initial.minimumK_, 300, 1e-9);
        const auto first = session.nextStep();
        ASSERT_TRUE(first);
        ASSERT_TRUE(session.beginStep());
        session.buildSystem();
        session.setupSolve();
        ASSERT_EQ(session.solve().status_, SolveStatus::Converged);
        const auto [residual, tolerance] = session.check();
        ASSERT_LE(residual, tolerance);
        auto fields = session.fields(false);
        // A consumer failure occurs after fields are computed, before commitStep.
        EXPECT_THROW(throw std::runtime_error("consumer failed"), std::runtime_error);
        ASSERT_TRUE(session.nextStep());
        EXPECT_EQ(session.nextStep()->index_, first->index_);
        EXPECT_DOUBLE_EQ(session.nextStep()->start_, first->start_);
        EXPECT_THROW(session.beginStep(), std::logic_error);
        session.commitStep();
        ASSERT_TRUE(session.nextStep());
        EXPECT_EQ(session.nextStep()->index_, 2);
        ASSERT_TRUE(session.beginStep());
        session.buildSystem();
        session.setupSolve();
        ASSERT_EQ(session.solve().status_, SolveStatus::Converged);
        const auto checked = session.check();
        ASSERT_LE(checked.first, checked.second);
        fields = session.fields(false);
        EXPECT_NEAR(fields.maximumK_, 300, 1e-8);
        session.commitStep();
        EXPECT_FALSE(session.nextStep());
    }

    std::shared_ptr<const PreparedThermalCase> prepareVariable(const CaseDefinition& definition) {
        auto data = casefixture::meshData();
        data.elements_[0].physicalTags_ = std::vector<std::int64_t>{11};
        return prepareCase(definition, std::make_shared<const mesh::Mesh>(std::move(data))).prepared_;
    }

    TEST_F(MemorySession, VariableSteadyUsesConfiguredInitialGuessAndCommitsOnlyOnce) {
        auto definition = casefixture::definition();
        definition.materials_[0].conductivity_ = expression::compileFunction({"T", "T/100", {}});
        definition.materials_[0].conductivityRange_ = std::array{250., 400.};
        definition.nonlinearSolver_.initialTemperature_ = 340;
        const auto input = prepareVariable(definition);
        ASSERT_TRUE(input);
        CaseSession session(input);
        ASSERT_TRUE(session.needsPicard());
        session.assemble();
        EXPECT_EQ(session.eventCount(), 0u);
        ASSERT_TRUE(session.beginStep());
        session.buildSystem();
        session.setupSolve();
        const auto report = session.solveNonlinear();
        ASSERT_EQ(report.status_, thermal::PicardStatus::converged);
        EXPECT_GT(report.iterations_, 0u);
        const auto [residual, threshold] = session.check();
        EXPECT_LE(residual, threshold);
        EXPECT_THROW(session.commitStep(), std::logic_error);
        const auto fields = session.fields(true);
        EXPECT_NEAR(fields.minimumK_, 300, 1e-7);
        EXPECT_NEAR(fields.maximumK_, 300, 1e-7);
        EXPECT_TRUE(fields.snapshot_);
        EXPECT_EQ(fields.energy_.status_, "unavailable");
        session.commitStep();
        EXPECT_FALSE(session.beginStep());
    }

    TEST_F(MemorySession, VariableTransientFreezesEndLoadsAndKeepsHistoryUntilCommit) {
        auto definition = casefixture::definition();
        casefixture::makeTransient(definition);
        definition.boundaries_.clear();
        definition.time_ = TimeOptions{0., 0.2, 0.1, 4};
        definition.materials_[0].volumetricHeatCapacity_ = expression::compileFunction({"T", "2*T", {}});
        definition.sources_.push_back(
            {"source", casefixture::group(2, 11), expression::compileFunction({"t", "10000+1000*t", {}})});
        const auto input = prepareVariable(definition);
        ASSERT_TRUE(input);
        CaseSession session(input);
        session.assemble();
        EXPECT_NEAR(session.fields(false, true).minimumK_, 300, 1e-10);
        double enthalpy = 90000;
        for (std::size_t step = 1; step <= 2; ++step) {
            ASSERT_TRUE(session.beginStep());
            session.buildSystem();
            session.setupSolve();
            if (step == 1) {
                EXPECT_EQ(session.solveNonlinear([] { return true; }).status_, thermal::PicardStatus::cancelled);
                EXPECT_THROW(session.commitStep(), std::logic_error);
                ASSERT_TRUE(session.nextStep());
                EXPECT_EQ(session.nextStep()->index_, 1u);
            }
            ASSERT_EQ(session.solveNonlinear().status_, thermal::PicardStatus::converged);
            const auto [residual, threshold] = session.check();
            EXPECT_LE(residual, threshold);
            const auto fields = session.fields(false);
            enthalpy += 0.1 * (10000 + 100 * step);
            EXPECT_NEAR(fields.minimumK_, std::sqrt(enthalpy), 1e-6);
            EXPECT_NEAR(fields.maximumK_, std::sqrt(enthalpy), 1e-6);
            ASSERT_TRUE(session.nextStep());
            EXPECT_EQ(session.nextStep()->index_, step);
            session.commitStep();
        }
        EXPECT_FALSE(session.nextStep());
    }

    TEST(BorrowedTimeAdvance, EventSplitPreservesNominalGridAndRejectsForeignCandidate) {
        const TimeOptions options{0, 1, .4, 8};
        const std::array<double, 3> events{0, .3, 1};
        ThermalScheduleState state;
        state.event_ = 1;
        auto next = algorithms::thermal::peekTimeStep(options, events, state);
        ASSERT_TRUE(next);
        EXPECT_DOUBLE_EQ(next->end_, .3);
        auto wrong = *next;
        wrong.end_ = .2;
        EXPECT_THROW(algorithms::thermal::acceptTimeStep(options, events, wrong, state), std::invalid_argument);
        EXPECT_DOUBLE_EQ(state.current_, 0);
        EXPECT_EQ(state.completed_, 0);
        algorithms::thermal::acceptTimeStep(options, events, *next, state);
        next = algorithms::thermal::peekTimeStep(options, events, state);
        ASSERT_TRUE(next);
        EXPECT_DOUBLE_EQ(next->end_, .4);
        EXPECT_EQ(state.nominal_, 1);
    }

    TEST(BorrowedReferenceBasis, WritesCallerStorageWithoutReplacingIt) {
        const fem::ElementKey key{mesh::CellFamily::Triangle};
        const std::array<std::array<double, 3>, 1> points{{{.25, .5, 0}}};
        std::array<double, 3> values{};
        std::array<double, 6> gradients{};
        const auto* storage = values.data();
        algorithms::fem::evaluateBasis(key, points, values, gradients);
        EXPECT_EQ(values.data(), storage);
        EXPECT_DOUBLE_EQ(values[0], .25);
        EXPECT_DOUBLE_EQ(values[1], .25);
        EXPECT_DOUBLE_EQ(values[2], .5);
        EXPECT_EQ(gradients, (std::array<double, 6>{-1, -1, 1, 0, 0, 1}));
    }
} // namespace
