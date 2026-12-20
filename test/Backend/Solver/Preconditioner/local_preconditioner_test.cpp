
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Pcg.cuh>
#include <Backend/Solver/Preconditioner/BlockCholesky.cuh>
#include <Backend/Solver/Preconditioner/BlockSor.cuh>
#include <Backend/Solver/Preconditioner/BlockSsor.cuh>
#include <Backend/Solver/Preconditioner/Diagonal.cuh>
#include <Backend/Solver/Preconditioner/Fsai.cuh>
#include <Backend/Solver/Preconditioner/Identity.cuh>
#include <Backend/Solver/Preconditioner/Jacobi.cuh>
#include <Backend/Solver/Smoother/BlockCholesky.cuh>
#include <Backend/Solver/Smoother/BlockSor.cuh>
#include <Backend/Solver/Smoother/BlockSsor.cuh>
#include <array>
#include <gtest/gtest.h>
#include <limits>

namespace {
    using namespace emberfield;

    class LocalPreconditioner : public ::testing::Test {
    protected:
        void SetUp() override {
            int n{};
            if (cudaGetDeviceCount(&n) != cudaSuccess || !n) {
                GTEST_SKIP();
            }
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        }
    };

    template <linalg::Scalar T, CsrIndex I = int>
    CsrMatrix<T, I> matrix(const std::vector<double>& a, int n) {
        std::vector<I> rp{0}, ci;
        std::vector<T> av;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (a[i * n + j] != 0) {
                    ci.push_back(j);
                    av.push_back(T(a[i * n + j]));
                }
            }
            rp.push_back(I(av.size()));
        }
        return CsrMatrix<T, I>(n, n, rp, ci, av);
    }

    std::vector<double> reference(const std::vector<double>& a, const std::vector<double>& b, int block, double omega,
                                  int sweeps, bool backward, std::vector<double> z = {}) {
        const int n = int(b.size());
        if (z.empty()) {
            z.assign(n, 0);
        }
        for (int begin = 0; begin < n; begin += block) {
            int end = std::min(n, begin + block);
            for (int s = 0; s < sweeps; ++s) {
                for (int row = 0; row < end - begin; ++row) {
                    int i = backward ? end - 1 - row : begin + row;
                    double sum = 0;
                    for (int j = begin; j < end; ++j) {
                        if (i != j) {
                            sum += a[i * n + j] * z[j];
                        }
                    }
                    z[i] = (1 - omega) * z[i] + omega * (b[i] - sum) / a[i * n + i];
                }
            }
        }
        return z;
    }

    class RecordingSmoother final : public Smoother<double> {
    public:
        RecordingSmoother(double increment, int& setups, std::vector<double>& inputs) :
            increment_(increment), setups_(setups), inputs_(inputs) {}

        void setup(const CsrMatrix<double>&) override { ++setups_; }

        void apply(const Vector<double>& rhs, Vector<double>& x) override {
            std::array<double, 1> input{}, value{};
            rhs.copyToHost(input);
            inputs_.push_back(input.front());
            x.copyToHost(value);
            value.front() += increment_;
            x.copyFromHost(value);
        }

    private:
        double increment_;
        int& setups_;
        std::vector<double>& inputs_;
    };

    TEST_F(LocalPreconditioner, IndependentSmoothingStagesComposeWithCorrections) {
        const auto a = matrix<double>({2.0}, 1);
        int preSetups = 0, postSetups = 0;
        std::vector<double> preInputs, postInputs;
        PreconditionerSmootherFactories<double> factories;
        factories.pre_ = [&] { return std::make_unique<RecordingSmoother>(1.0, preSetups, preInputs); };
        factories.post_ = [&] { return std::make_unique<RecordingSmoother>(0.5, postSetups, postInputs); };
        factories.preApplications_ = 2;
        factories.postApplications_ = 3;

        Identity<double> identity(factories);
        DiagonalPreconditioner<double> diagonal(factories);
        const JacobiPreOptions<double> jacobiOptions{2, 0.5};
        JacobiPreconditioner<double> jacobi(jacobiOptions, factories);
        BlockSsor<double> block({}, factories);
        Fsai<double> fsai({}, factories);
        const std::array<Preconditioner<double>*, 5> actions{&identity, &diagonal, &jacobi, &block, &fsai};
        const std::array expected{5.5, 4.5, 4.25, 4.5, 4.5};
        const std::array rhs{6.0};
        Vector<double> x(rhs);
        for (std::size_t i = 0; i < actions.size(); ++i) {
            actions[i]->setup(a);
            for (int use = 0; use < 2; ++use) {
                x.copyFromHost(rhs);
                actions[i]->apply(x, x);
                std::array<double, 1> result{};
                x.copyToHost(result);
                EXPECT_DOUBLE_EQ(result.front(), expected[i]);
            }
        }
        EXPECT_EQ(preSetups, 5);
        EXPECT_EQ(postSetups, 5);
        EXPECT_EQ(preInputs, std::vector<double>(20, 6.0));
        EXPECT_EQ(postInputs, std::vector<double>(30, 6.0));
    }

    TEST_F(LocalPreconditioner, FailedSmootherSetupPreservesPreviousCorrectionAndZeroSkipsFactory) {
        const auto a = matrix<double>({2.0}, 1);
        const auto different = matrix<double>({4.0}, 1);
        bool reject = false;
        int zeroCalls = 0, postSetups = 0;
        std::vector<double> postInputs;
        PreconditionerSmootherFactories<double> factories;
        factories.preApplications_ = 0;
        factories.pre_ = [&]() -> std::unique_ptr<Smoother<double>> {
            ++zeroCalls;
            return {};
        };
        factories.post_ = [&]() -> std::unique_ptr<Smoother<double>> {
            if (reject) {
                return {};
            }
            return std::make_unique<RecordingSmoother>(0.5, postSetups, postInputs);
        };

        DiagonalPreconditioner<double> diagonal(factories);
        diagonal.setup(a);
        reject = true;
        EXPECT_THROW(diagonal.setup(different), std::invalid_argument);
        const std::array rhs{6.0};
        Vector<double> x(rhs);
        diagonal.apply(x, x);
        std::array<double, 1> result{};
        x.copyToHost(result);
        EXPECT_DOUBLE_EQ(result.front(), 3.5);
        EXPECT_EQ(zeroCalls, 0);
        EXPECT_EQ(postSetups, 1);
    }

    const std::vector<double> dense{4,  -1, .5, 0,  0,  -1, 5,   -2, .3, 0,  .5,  -2, 6,
                                    -1, .2, 0,  .3, -1, 4,  -.5, 0,  0,  .2, -.5, 3};
    const std::vector<double> right{1, -2, 3, 4, -1};

    TEST_F(LocalPreconditioner, SorSsorMatchIndependentCpuAcrossPrecisionsAndWideIndices) {
        const auto exercise = [&]<linalg::Scalar T, CsrIndex I>() {
            auto a = matrix<T, I>(dense, 5);
            std::vector<T> b(right.begin(), right.end());
            Vector<T> rhs{std::span<const T>(b)}, z(5);
            for (T omega : {T(.5), T(1), T(1.3), T(1.8)}) {
                for (int block : {1, 2, 5}) {
                    for (auto method :
                         {LocalRelaxation::ForwardSor, LocalRelaxation::BackwardSor, LocalRelaxation::Ssor}) {
                        const int sweeps = method == LocalRelaxation::Ssor ? 1 : 3;
                        const auto apply = [&](Preconditioner<T, I>& p) {
                            p.setup(a);
                            p.apply(rhs, z);
                        };
                        if (method == LocalRelaxation::Ssor) {
                            BlockSsorPreOptions<T> options;
                            options.omega_ = omega;
                            options.blockSize_ = block;
                            BlockSsor<T, I> p(options);
                            apply(p);
                        }
                        else {
                            BlockSorPreOptions<T> options;
                            options.omega_ = omega;
                            options.blockSize_ = block;
                            options.localSweeps_ = sweeps;
                            options.backward_ = method == LocalRelaxation::BackwardSor;
                            BlockSor<T, I> p(options);
                            apply(p);
                        }
                        auto expected = reference(dense, right, block, double(omega), sweeps,
                                                  method == LocalRelaxation::BackwardSor);
                        if (method == LocalRelaxation::Ssor) {
                            expected = reference(dense, right, block, double(omega), 1, true, std::move(expected));
                        }
                        const auto actual = linalg::detail::hostCopy(z);
                        for (int i = 0; i < 5; ++i) {
                            EXPECT_NEAR(actual[i], expected[i], (std::same_as<T, float> ? 2e-6 : 2e-14));
                        }
                    }
                }
            }
        };
        exercise.template operator()<float, int>();
        exercise.template operator()<double, std::int64_t>();
        exercise.template operator()<double, long long>();
    }

    TEST_F(LocalPreconditioner, FsaiOverlappingPatternMatchesReferenceAndAliases) {
        const auto exercise = []<linalg::Scalar T, CsrIndex I>() {
            const auto a = matrix<T, I>({2, -1, 0, -1, 2, -1, 0, -1, 2}, 3);
            Fsai<T, I> action;
            action.setup(a);
            Vector<T> rhs(std::vector<T>{1, 2, 3}, PinnedMemory{});
            action.apply(rhs, rhs);
            const auto actual = linalg::detail::hostCopy(rhs);
            const T tolerance = 16 * std::numeric_limits<T>::epsilon();
            // 末行只选择列 1，并在该列与第 1 行重叠。
            EXPECT_NEAR(actual[0], T(4) / T(3), tolerance);
            EXPECT_NEAR(actual[1], T(3), tolerance);
            EXPECT_NEAR(actual[2], T(8) / T(3), tolerance);
            EXPECT_EQ(rhs.memoryType(), MemoryType::Pinned);
        };
        exercise.template operator()<float, int>();
        exercise.template operator()<double, std::int64_t>();
    }

    TEST_F(LocalPreconditioner, FsaiFullPatternAndDiagonalLimit) {
        auto a = matrix<double>({4, 1, 2, 1, 3, 1, 2, 1, 5}, 3);
        const std::vector<double> expected{1, 2, -1};
        Vector<double> rhs(std::vector<double>{4, 6, -1}), x(3);
        Fsai<double> full;
        EXPECT_THROW(full.apply(rhs, x), std::logic_error);
        full.setup(a);
        full.apply(rhs, x);
        auto actual = linalg::detail::hostCopy(x);
        for (int i = 0; i < 3; ++i) {
            EXPECT_NEAR(actual[i], expected[i], 2e-14);
        }

        EXPECT_THROW(full.setup(matrix<double>({1, 2, 2, 1}, 2)), std::invalid_argument);
        EXPECT_THROW(full.setup(matrix<double>({2, 1, 0, 2}, 2)), std::invalid_argument);
        full.apply(rhs, x);
        EXPECT_EQ(linalg::detail::hostCopy(x), actual);

        FsaiPreOptions<double> options;
        options.maxRowEntries_ = 1;
        Fsai<double> diagonal(options);
        diagonal.setup(a);
        diagonal.apply(rhs, x);
        actual = linalg::detail::hostCopy(x);
        EXPECT_NEAR(actual[0], 1, 2e-14);
        EXPECT_NEAR(actual[1], 2, 2e-14);
        EXPECT_NEAR(actual[2], -.2, 2e-14);

        options.maxDeviceBytes_ = 1;
        Fsai<double> tiny(options);
        EXPECT_THROW(tiny.setup(a), std::length_error);
    }

    TEST_F(LocalPreconditioner, FsaiSelectsNormalizedStrongestNeighbor) {
        const auto a = matrix<double>({16, 0, 2, 0, 1, 1, 2, 1, 4}, 3);
        FsaiPreOptions<double> options;
        options.maxRowEntries_ = 2;
        Fsai<double> action(options);
        action.setup(a);
        Vector<double> rhs(std::vector<double>{16, 2, 5}), x(3);
        action.apply(rhs, x);
        const auto actual = linalg::detail::hostCopy(x);
        EXPECT_NEAR(actual[0], 1, 2e-14);
        EXPECT_NEAR(actual[1], 1, 2e-14);
        EXPECT_NEAR(actual[2], 1, 2e-14);
    }

    TEST_F(LocalPreconditioner, CholeskySolvesEachPrincipalBlockAndFullBlock) {
        for (int block : {1, 2, 5}) {
            BlockCholeskyPreOptions o;
            o.blockSize_ = block;
            BlockCholesky<double> p(o);
            p.setup(matrix<double>(dense, 5));
            Vector<double> rhs(right), z(5);
            p.apply(rhs, z);
            auto v = linalg::detail::hostCopy(z);
            for (int i = 0; i < 5; ++i) {
                double sum = 0;
                for (int j = (i / block) * block; j < std::min(5, (i / block + 1) * block); ++j) {
                    sum += dense[i * 5 + j] * v[j];
                }
                EXPECT_NEAR(sum, right[i], 2e-14);
            }
        }
    }

    TEST_F(LocalPreconditioner, AliasMemoryStrategiesSourceOwnershipAndSetupRollback) {
        BlockSsor<double> p;
        auto a = matrix<double>(dense, 5);
        p.setup(a);
        a.copyValuesFromHost(std::vector<double>(a.nonZeroCount(), 0));
        for (MemoryStrategy strategy : {MemoryStrategy(GlobalMemory{}), MemoryStrategy(PinnedMemory{}),
                                        MemoryStrategy(MappedMemory{}), MemoryStrategy(ManagedMemory{})}) {
            Vector<double> b(std::span<const double>(right), strategy);
            auto* address = b.values().data();
            p.apply(b, b);
            EXPECT_EQ(address, b.values().data());
            auto expected = reference(dense, right, 5, 1., 1, false);
            expected = reference(dense, right, 5, 1., 1, true, expected);
            auto v = linalg::detail::hostCopy(b);
            for (int i = 0; i < 5; ++i) {
                EXPECT_NEAR(v[i], expected[i], 2e-14);
            }
        }
        EXPECT_THROW(p.setup(a), std::invalid_argument);
        Vector<double> rhs(right), z(5);
        p.apply(rhs, z);
        BlockSsor<double> moved(std::move(p));
        EXPECT_THROW(p.apply(rhs, z), std::logic_error);
        moved.apply(rhs, z);
        Vector<double> shortVector(4);
        EXPECT_THROW(moved.apply(shortVector, z), std::invalid_argument);
    }

    TEST_F(LocalPreconditioner, RejectsInvalidOptionsStructureSymmetryPivotsAndBudgets) {
        BlockSsorPreOptions<double> o;
        o.omega_ = 0;
        EXPECT_THROW((BlockSsor<double>(o)), std::invalid_argument);
        BlockSorPreOptions<double> sor;
        sor.localSweeps_ = 0;
        EXPECT_THROW((BlockSor<double>(sor)), std::invalid_argument);
        o = {};
        o.blockSize_ = 129;
        EXPECT_THROW((BlockSsor<double>(o)), std::invalid_argument);
        o = {};
        o.blockOffsets_ = {0, 2, 2, 5};
        BlockSsor<double> invalid(o);
        EXPECT_THROW(invalid.setup(matrix<double>(dense, 5)), std::invalid_argument);
        o = {};
        o.maxDeviceBytes_ = 1;
        BlockSsor<double> tiny(o);
        EXPECT_THROW(tiny.setup(matrix<double>(dense, 5)), std::length_error);
        o = {};
        BlockSsor<double> p(o);
        auto asymmetric = dense;
        asymmetric[1] = -.9;
        EXPECT_THROW(p.setup(matrix<double>(asymmetric, 5)), std::invalid_argument);
        auto bad = dense;
        bad[0] = -1;
        EXPECT_THROW(p.setup(matrix<double>(bad, 5)), std::invalid_argument);
        BlockCholesky<double> chol;
        EXPECT_THROW(chol.setup(matrix<double>({1, 2, 2, 1}, 2)), std::invalid_argument);
        EXPECT_THROW(p.setup(CsrMatrix<double>{}), std::invalid_argument);
        auto nan = dense;
        nan[0] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(p.setup(matrix<double>(nan, 5)), std::invalid_argument);
    }

    TEST_F(LocalPreconditioner, ExplicitBlocksDuplicateCanonicalizationAndNonfiniteOutputProtection) {
        CsrMatrix<double> a(2, 2, std::vector<int>{0, 3, 5}, std::vector<int>{1, 0, 0, 1, 0},
                            std::vector<double>{-1, 1, 1, 2, -1});
        BlockSsorPreOptions<double> o;
        o.blockOffsets_ = {0, 1, 2};
        BlockSsor<double> p(o);
        p.setup(a);
        Vector<double> rhs(std::vector<double>{2, 4}), z(std::vector<double>{9, 8});
        p.apply(rhs, z);
        EXPECT_EQ(linalg::detail::hostCopy(z), (std::vector<double>{1, 2}));
        Vector<double> bad(std::vector<double>{std::numeric_limits<double>::infinity(), 1});
        EXPECT_THROW(p.apply(bad, z), std::runtime_error);
        EXPECT_EQ(linalg::detail::hostCopy(z), (std::vector<double>{1, 2}));
        CsrMatrix<double> zero(1, 1, std::vector<int>{0, 2}, std::vector<int>{0, 0}, std::vector<double>{1, -1});
        EXPECT_THROW(p.setup(zero), std::invalid_argument);
    }

    TEST_F(LocalPreconditioner, DiagonalHasPositiveContractAliasAndIndependentStorage) {
        DiagonalPreconditioner<double, long long> p;
        Vector<double> rhs(right), z(5);
        EXPECT_THROW(p.apply(rhs, z), std::logic_error);
        p.setup(matrix<double, long long>(dense, 5));
        p.apply(rhs, rhs);
        auto v = linalg::detail::hostCopy(rhs);
        for (int i = 0; i < 5; ++i) {
            EXPECT_DOUBLE_EQ(v[i], right[i] / dense[i * 5 + i]);
        }
        EXPECT_THROW(p.setup(matrix<double, long long>({-1}, 1)), std::invalid_argument);
        Vector<double> bad(std::vector<double>{1, 2, std::numeric_limits<double>::quiet_NaN(), 4, 5});
        EXPECT_THROW(p.apply(bad, z), std::runtime_error);
    }

    TEST_F(LocalPreconditioner, SmootherPreservesInitialGuessAndAliasAcrossOuterSweeps) {
        auto a = matrix<double>(dense, 5);
        BlockSsorSmrOptions<double> o;
        o.blockSize_ = 2;
        o.outerSweeps_ = 3;
        o.damping_ = .8;
        BlockSsorSmoother<double> smoother(o);
        smoother.setup(a);
        std::vector<double> initial{1, -1, .5, 2, 3};
        Vector<double> rhs(right), x(initial);
        smoother.apply(rhs, x);
        auto expected = initial;
        for (int k = 0; k < 3; ++k) {
            auto residual = right;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j) {
                    residual[i] -= dense[i * 5 + j] * expected[j];
                }
            }
            auto d = reference(dense, residual, 2, 1., 1, false);
            d = reference(dense, residual, 2, 1., 1, true, d);
            for (int i = 0; i < 5; ++i) {
                expected[i] += .8 * d[i];
            }
        }
        auto actual = linalg::detail::hostCopy(x);
        for (int i = 0; i < 5; ++i) {
            EXPECT_NEAR(actual[i], expected[i], 2e-13);
        }
        x.copyFromHost(right);
        smoother.apply(x, x);
        EXPECT_TRUE(std::isfinite(linalg::detail::hostCopy(x)[0]));
    }

    TEST_F(LocalPreconditioner, FullBlockCholeskySmoothingCorrectsNonzeroInitialGuess) {
        BlockCholeskySmrOptions<double> options;
        options.blockOffsets_ = {0, 5};
        BlockCholeskySmoother<double> smoother(options);
        smoother.setup(matrix<double>(dense, 5));
        Vector<double> rhs(right), x(std::vector<double>{1, -1, .5, 2, 3});
        smoother.apply(rhs, x);
        const auto actual = linalg::detail::hostCopy(x);
        for (int i = 0; i < 5; ++i) {
            double value = 0;
            for (int j = 0; j < 5; ++j) {
                value += dense[i * 5 + j] * actual[j];
            }
            EXPECT_NEAR(value, right[i], 2e-14);
        }
    }

    TEST_F(LocalPreconditioner, CgAndBiCgStabConvergeWithTrueResidualAndAmgSmootherFactory) {
        auto a = matrix<double>(dense, 5);
        Vector<double> rhs(right), x(std::vector<double>(5));
        PcgSolverOptions<double> cg;
        cg.relativeTolerance_ = 1e-11;
        Pcg<double> solver(cg, std::make_unique<BlockSsor<double>>());
        solver.setup(a);
        EXPECT_EQ(solver.apply(rhs, x).status_, SolveStatus::Converged);
        BlockSorPreOptions<double> o;
        o.blockSize_ = 2;
        BiCgStabSolverOptions<double> bi;
        bi.relativeTolerance_ = 1e-10;
        BiCgStab<double> other(bi, std::make_unique<BlockSor<double>>(o));
        other.setup(a);
        x.copyFromHost(std::vector<double>(5));
        EXPECT_EQ(other.apply(rhs, x).status_, SolveStatus::Converged);
        BlockSsorSmrOptions<double> smoothing;
        smoothing.blockSize_ = o.blockSize_;
        AmgPreOptions<double> amgOptions;
        amgOptions.coarseRows_ = 2;
        for (auto cycle : {AmgCycle::V, AmgCycle::W, AmgCycle::F}) {
            amgOptions.cycle_ = cycle;
            auto amg = std::make_unique<Amg<double>>(
                amgOptions, [smoothing]() { return std::make_unique<BlockSsorSmoother<double>>(smoothing); });
            BiCgStab<double> multigrid(bi, std::move(amg));
            multigrid.setup(a);
            x.copyFromHost(std::vector<double>(5));
            EXPECT_EQ(multigrid.apply(rhs, x).status_, SolveStatus::Converged);
        }
    }

    TEST_F(LocalPreconditioner, DeviceSwitchRestorationAndWrongDeviceRejection) {
        int count{};
        ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
        if (count < 2) {
            GTEST_SKIP();
        }
        BlockSsor<double> p;
        p.setup(matrix<double>(dense, 5));
        Vector<double> b(right), z(5);
        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        p.apply(b, z);
        int current{};
        ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
        EXPECT_EQ(current, 1);
        Vector<double> other(5);
        EXPECT_THROW(p.apply(other, z), std::invalid_argument);
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    }

    TEST_F(LocalPreconditioner, SsorOperatorIsSymmetricPositiveAndLinear) {
        for (double omega : {0.4, 1., 1.7}) {
            BlockSsorPreOptions<double> o;
            o.omega_ = omega;
            o.blockSize_ = 2;
            BlockSsor<double> p(o);
            p.setup(matrix<double>(dense, 5));
            std::vector<double> op(25);
            Vector<double> rhs(5), z(5);
            for (int j = 0; j < 5; ++j) {
                std::vector<double> e(5);
                e[j] = 1;
                rhs.copyFromHost(e);
                p.apply(rhs, z);
                auto v = linalg::detail::hostCopy(z);
                for (int i = 0; i < 5; ++i) {
                    op[i * 5 + j] = v[i];
                }
            }
            double quadratic = 0;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j) {
                    EXPECT_NEAR(op[i * 5 + j], op[j * 5 + i], 1e-14);
                    quadratic += right[i] * op[i * 5 + j] * right[j];
                }
            }
            EXPECT_GT(quadratic, 0);
            auto factor = op;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double v = factor[i * 5 + j];
                    for (int k = 0; k < j; ++k) {
                        v -= factor[i * 5 + k] * factor[j * 5 + k];
                    }
                    if (i == j) {
                        ASSERT_GT(v, 0);
                        factor[i * 5 + j] = std::sqrt(v);
                    }
                    else {
                        factor[i * 5 + j] = v / factor[j * 5 + j];
                    }
                }
            }
            rhs.copyFromHost(right);
            p.apply(rhs, z);
            auto actual = linalg::detail::hostCopy(z);
            for (int i = 0; i < 5; ++i) {
                double expected = 0;
                for (int j = 0; j < 5; ++j) {
                    expected += op[i * 5 + j] * right[j];
                }
                EXPECT_NEAR(actual[i], expected, 2e-14);
            }
        }
    }

    TEST_F(LocalPreconditioner, MaximumBlockShortTailAndMoreThanOneThreadBlock) {
        constexpr int n = 513;
        std::vector<double> d(n * n), b(n, 1);
        for (int i = 0; i < n; ++i) {
            d[i * n + i] = 4;
            if (i) {
                d[i * n + i - 1] = -1;
                d[(i - 1) * n + i] = -1;
            }
        }
        auto a = matrix<double, long long>(d, n);
        for (std::size_t block : {1, 128}) {
            BlockCholeskyPreOptions o;
            o.blockSize_ = block;
            BlockCholesky<double, long long> p(o);
            p.setup(a);
            Vector<double> rhs(b), z(n);
            p.apply(rhs, z);
            auto v = linalg::detail::hostCopy(z);
            for (int i = 0; i < n; ++i) {
                double value = 4 * v[i];
                if (i % block) {
                    value -= v[i - 1];
                }
                if ((i + 1) % block && i + 1 < n) {
                    value -= v[i + 1];
                }
                EXPECT_NEAR(value, 1, 2e-14);
            }
        }
    }

    TEST_F(LocalPreconditioner, FloatCholeskyWideIndicesRollbackAndSmootherAliasOracle) {
        BlockCholeskyPreOptions o;
        BlockCholesky<float, long long> p(o);
        auto a = matrix<float, long long>(dense, 5);
        p.setup(a);
        std::vector<float> b(right.begin(), right.end());
        Vector<float> rhs(b), x(5);
        p.apply(rhs, x);
        auto original = linalg::detail::hostCopy(x);
        EXPECT_THROW(p.setup(matrix<float, long long>({1, 2, 2, 1}, 2)), std::invalid_argument);
        p.apply(rhs, x);
        EXPECT_EQ(original, linalg::detail::hostCopy(x));
        for (int i = 0; i < 5; ++i) {
            double value = 0;
            for (int j = 0; j < 5; ++j) {
                value += dense[i * 5 + j] * original[j];
            }
            EXPECT_NEAR(value, right[i], 2e-6);
        }
        BlockSsorSmrOptions<double> d;
        d.blockSize_ = 2;
        d.outerSweeps_ = 2;
        d.damping_ = .7;
        BlockSsorSmoother<double> smoother(d);
        smoother.setup(matrix<double>(dense, 5));
        auto expected = right;
        for (int sweep = 0; sweep < 2; ++sweep) {
            auto residual = right;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j) {
                    residual[i] -= dense[i * 5 + j] * expected[j];
                }
            }
            auto correction = reference(dense, residual, 2, 1., 1, false);
            correction = reference(dense, residual, 2, 1., 1, true, correction);
            for (int i = 0; i < 5; ++i) {
                expected[i] += .7 * correction[i];
            }
        }
        for (MemoryStrategy strategy : {MemoryStrategy(GlobalMemory{}), MemoryStrategy(PinnedMemory{}),
                                        MemoryStrategy(MappedMemory{}), MemoryStrategy(ManagedMemory{})}) {
            Vector<double> alias(std::span<const double>(right), strategy);
            auto* address = alias.values().data();
            smoother.apply(alias, alias);
            EXPECT_EQ(address, alias.values().data());
            auto result = linalg::detail::hostCopy(alias);
            for (int i = 0; i < 5; ++i) {
                EXPECT_NEAR(result[i], expected[i], 2e-13);
            }
        }
        Vector<double> good(right), output(right),
            bad(std::vector<double>{1, 2, 3, 4, std::numeric_limits<double>::quiet_NaN()});
        EXPECT_THROW(smoother.apply(bad, output), std::runtime_error);
        EXPECT_EQ(linalg::detail::hostCopy(output), right);
        EXPECT_THROW(smoother.setup(matrix<double>({1, 2, 3, 1}, 2)), std::invalid_argument);
        output.copyFromHost(right);
        smoother.apply(good, output);
        auto result = linalg::detail::hostCopy(output);
        for (int i = 0; i < 5; ++i) {
            EXPECT_NEAR(result[i], expected[i], 2e-13);
        }
    }
} // namespace
