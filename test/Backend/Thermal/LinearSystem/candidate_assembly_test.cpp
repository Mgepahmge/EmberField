#include <Backend/Thermal/LinearSystem/CandidateAssembly.cuh>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
    using namespace emberfield;
    using namespace emberfield::systems;
    using namespace emberfield::thermal;

    constexpr std::array<std::uint64_t, 1> constrained{0};
    constexpr std::array prescribed{300.};
    constexpr std::array nodal{300., 302., 304., 306.};
    constexpr std::array previousNodal{299., 301., 303., 305.};
    constexpr std::array externalLoad{600., 305., 6., 0.};
    constexpr std::array localK{2., -1., -1., -1., 1., 0., -1., 0., 1., 4., -2., -2., -2., 2., 0., -2., 0., 2.};
    constexpr std::array localM{2., 1., 1., 1., 2., 1., 1., 1., 2., 4., 2., 2., 2., 4., 2., 2., 2., 4.};
    constexpr std::array localH{-3., -1., 2., -2., 4., 6.};
    constexpr std::array status{MaterialElementStatus{MaterialElementCode::ok, 0, 0.125},
                                MaterialElementStatus{MaterialElementCode::ok, 0, 0.375}};

    class CandidateAssemblyTest : public testing::Test {
    protected:
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
                GTEST_SKIP() << "CUDA unavailable";
            }
            const std::vector<assembly::DofList> stencils{{0, 1, 2}, {1, 2, 3}, {0, 3}};
            plan = assembly::buildAssemblyPlan(4, stencils);
            std::vector<double> entries(plan->columns().size());
            const auto& offsets = plan->rowOffsets();
            for (std::size_t row = 0; row < 2; ++row) {
                for (auto i = offsets[row]; i < offsets[row + 1]; ++i) {
                    if (plan->columns()[i] == static_cast<assembly::Index>(row)) {
                        entries[i] = 2. - static_cast<double>(row);
                    }
                }
            }
            convection = Matrix(4, 4, offsets, plan->columns(), entries);
            load = Vector<double>(externalLoad);
            temperature = Vector<double>(nodal);
            inputK = CudaBuffer<double>(localK);
            inputStatus = CudaBuffer<MaterialElementStatus>(status);
        }

        static std::array<double, 4> host(const Vector<double>& vector) {
            std::array<double, 4> result{};
            vector.copyToHost(result);
            return result;
        }

        static std::array<double, 16> dense(const Matrix& matrix) {
            std::vector<assembly::Index> offsets(5), columns(matrix.nonZeroCount());
            std::vector<double> entries(matrix.nonZeroCount());
            matrix.rowOffsets().copyToHost(offsets);
            matrix.columnIndices().copyToHost(columns);
            matrix.values().copyToHost(entries);
            std::array<double, 16> result{};
            for (std::size_t row = 0; row < 4; ++row) {
                for (auto i = offsets[row]; i < offsets[row + 1]; ++i) {
                    result[row * 4 + columns[i]] = entries[i];
                }
            }
            return result;
        }

        std::shared_ptr<const assembly::AssemblyPlan> plan;
        Matrix convection;
        Vector<double> load;
        Vector<double> temperature;
        CudaBuffer<double> inputK;
        CudaBuffer<MaterialElementStatus> inputStatus;
    };

    TEST_F(CandidateAssemblyTest, ReassemblesSteadyValuesAndKeepsReactions) {
        CandidateAssembly candidate(plan, 2, convection, load, constrained, prescribed);
        const std::array batches{CandidateElementBatch{0, inputStatus, inputK, nullptr, nullptr}};
        EXPECT_THROW(static_cast<void>(candidate.buildFrozenSystem()), std::logic_error);
        const auto first = candidate.evaluate(batches, temperature);
        EXPECT_NEAR(first.freeNorm_, std::hypot(13., 2., 8.), 1e-12);
        EXPECT_EQ(first.enthalpyPowerError_, 0);
        EXPECT_EQ(host(candidate.residual()), (std::array{-6., -13., 2., 8.}));
        const auto frozen = candidate.buildFrozenSystem();
        EXPECT_EQ(host(frozen.rhs()), (std::array{300., 605., 306., 0.}));
        const std::array expectedK{1., 0., 0., 0., 0., 6., -2., -2., 0., -2., 3., 0., 0., -2., 0., 2.};
        EXPECT_EQ(dense(frozen.matrix()), expectedK);

        const auto repeated = candidate.evaluate(batches, temperature);
        EXPECT_EQ(repeated.freeNorm_, first.freeNorm_);
        EXPECT_EQ(host(candidate.residual()), (std::array{-6., -13., 2., 8.}));
        auto largerK = localK;
        for (auto& value : largerK) {
            value *= 2;
        }
        inputK.copyFromHost(largerK);
        static_cast<void>(candidate.evaluate(batches, temperature));
        EXPECT_EQ(host(candidate.residual()), (std::array{-12., -23., 10., 16.}));
        EXPECT_EQ(dense(frozen.matrix()), expectedK);
    }

    TEST_F(CandidateAssemblyTest, UsesActualEnthalpyForResidualAndCapacityForFrozenSystem) {
        const Vector<double> previous(previousNodal);
        CandidateAssembly candidate(plan, 2, convection, load, constrained, prescribed, CandidateHistory{previous, 2.});
        const CudaBuffer<double> mass0{std::span<const double>(localM).first(9)};
        CudaBuffer<double> mass1{std::span<const double>(localM).last(9)};
        const CudaBuffer<double> k0{std::span<const double>(localK).first(9)};
        const CudaBuffer<double> k1{std::span<const double>(localK).last(9)};
        const CudaBuffer<double> storage0{std::span<const double>(localH).first(3)};
        const CudaBuffer<double> storage1{std::span<const double>(localH).last(3)};
        const CudaBuffer<MaterialElementStatus> status0{std::span<const MaterialElementStatus>(status).first(1)};
        const CudaBuffer<MaterialElementStatus> status1{std::span<const MaterialElementStatus>(status).last(1)};
        const std::array batches{CandidateElementBatch{0, status0, k0, &mass0, &storage0},
                                 CandidateElementBatch{1, status1, k1, &mass1, &storage1}};
        const auto result = candidate.evaluate(batches, temperature);
        EXPECT_NEAR(result.freeNorm_, std::hypot(14.5, 5., 11.), 1e-12);
        EXPECT_EQ(result.enthalpyPowerError_, 0.25);
        EXPECT_EQ(host(candidate.residual()), (std::array{-7.5, -14.5, 5., 11.}));
        const auto frozen = candidate.buildFrozenSystem();
        EXPECT_EQ(host(frozen.rhs()), (std::array{300., 2267., 1971., 1214.}));
        EXPECT_EQ(dense(frozen.matrix()),
                  (std::array{1., 0., 0., 0., 0., 9., -0.5, -1., 0., -0.5, 6., 1., 0., -1., 1., 4.}));

        constexpr std::array updatedMass{8., 4., 4., 4., 8., 4., 4., 4., 8.};
        mass1.copyFromHost(updatedMass);
        const auto repeated = candidate.evaluate(batches, temperature);
        EXPECT_EQ(repeated.freeNorm_, result.freeNorm_);
        EXPECT_EQ(repeated.enthalpyPowerError_, result.enthalpyPowerError_);
        const auto updated = candidate.buildFrozenSystem();
        EXPECT_EQ(dense(updated.matrix())[5], 11.);
        EXPECT_EQ(host(updated.rhs())[1], 3477.);
    }

    TEST_F(CandidateAssemblyTest, RejectsInvalidCandidatesAndCanRetryWithSameResources) {
        CandidateAssembly candidate(plan, 2, convection, load, constrained, prescribed);
        const std::array batches{CandidateElementBatch{0, inputStatus, inputK, nullptr, nullptr}};
        static_cast<void>(candidate.evaluate(batches, temperature));
        auto failed = status;
        failed[1] = {MaterialElementCode::invalidSample, 2, 0};
        inputStatus.copyFromHost(failed);
        try {
            static_cast<void>(candidate.evaluate(batches, temperature));
            FAIL() << "Expected candidate assembly diagnostic";
        }
        catch (const CandidateAssemblyError& error) {
            EXPECT_EQ(error.cell(), 1u);
            EXPECT_EQ(error.status().point_, 2u);
        }
        EXPECT_THROW(static_cast<void>(candidate.residual()), std::logic_error);
        EXPECT_THROW(static_cast<void>(candidate.buildFrozenSystem()), std::logic_error);
        inputStatus.copyFromHost(status);
        auto wrong = nodal;
        wrong[0] = 301;
        const Vector<double> unprojected(wrong);
        EXPECT_THROW(static_cast<void>(candidate.evaluate(batches, unprojected)), std::overflow_error);
        EXPECT_THROW(static_cast<void>(candidate.evaluate({}, temperature)), std::invalid_argument);
        static_cast<void>(candidate.evaluate(batches, temperature));
        EXPECT_EQ(host(candidate.residual()), (std::array{-6., -13., 2., 8.}));
    }

    TEST_F(CandidateAssemblyTest, AllConstrainedRowsRetainReactionAndHaveZeroFreeNorm) {
        constexpr std::array<std::uint64_t, 4> allDofs{0, 1, 2, 3};
        CandidateAssembly candidate(plan, 2, convection, load, allDofs, nodal);
        const std::array batches{CandidateElementBatch{0, inputStatus, inputK, nullptr, nullptr}};
        const auto result = candidate.evaluate(batches, temperature);
        EXPECT_EQ(result.freeNorm_, 0);
        EXPECT_EQ(host(candidate.residual()), (std::array{-6., -13., 2., 8.}));
        EXPECT_EQ(host(candidate.buildFrozenSystem().rhs()), nodal);
    }
} // namespace
