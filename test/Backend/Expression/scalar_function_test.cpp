#include <Backend/Expression/ScalarFunction.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace {
    using namespace emberfield;
    using expression::Result;
    using expression::SegmentDefinition;
    using expression::Status;

    TEST(ScalarFunction, ParsesAndFoldsWithSpecifiedPrecedence) {
        struct Example {
            std::string_view formula;
            double expected;
        };

        const Example examples[]{{"10 + 2 * 3", 16},
                                 {"2^3^2", 512},
                                 {"-2^2", -4},
                                 {"(-2)^2", 4},
                                 {"2^-3", 0.125},
                                 {"8/4/2", 1},
                                 {"8-4-2", 2},
                                 {"+1.2E+3 + .5 + 1.", 1201.5},
                                 {"sin(pi/2) + cos(0) + tan(pi/4) + log(e) + exp(0)", 5},
                                 {"max(min( sqrt(9), 4 ), abs(-2))", 3}};
        for (const auto& [formula, expected] : examples) {
            SCOPED_TRACE(formula);
            const ScalarFunction function("theta", formula);
            const auto value = function.constantValue();
            ASSERT_TRUE(value);
            EXPECT_NEAR(*value, expected, 1e-12);
            EXPECT_EQ(function.evaluate(50).status, Status::ok);
        }
        const auto program = expression::compile("T", "T + 2 * 3", {});
        ASSERT_EQ(program.instructions.size(), 3u);
        EXPECT_EQ(program.instructions[1].value, 6);
        EXPECT_FALSE(ScalarFunction("T", "T - T + 15").constantValue());
        EXPECT_EQ(ScalarFunction("theta", "10 * theta").evaluate(4).value, 40);
    }

    TEST(ScalarFunction, ChecksSyntaxAndCapacityDuringPreparation) {
        for (const auto formula : {"", "2T", "2(T-1)", "sin()", "min(1)", "sqrt(1,2)", "T = 1", "1e+", "1e999", "(T",
                                   "t", "pi(0)", "sin(T, T, T)"}) {
            SCOPED_TRACE(formula);
            EXPECT_THROW(ScalarFunction("T", formula), std::invalid_argument);
        }
        for (const auto name : {"", "2T", "T x", "t_x", "pi", "e", "min"}) {
            SCOPED_TRACE(name);
            EXPECT_THROW(ScalarFunction(name, "1"), std::invalid_argument);
        }
        EXPECT_THROW(ScalarFunction("T", std::string(expression::maxExpressionBytes + 1, '1')), std::invalid_argument);
        const std::string nested = std::string(128, '(') + "T" + std::string(128, ')');
        EXPECT_THROW(ScalarFunction("T", nested), std::invalid_argument);
        std::string uncollapsed = "T";
        // 右结合乘方在运算前保留每层的左操作数。
        for (std::size_t i = 0; i < expression::stackCapacity; ++i) {
            uncollapsed += "^T";
        }
        EXPECT_THROW(ScalarFunction("T", uncollapsed), std::invalid_argument);
        try {
            const std::array segments{SegmentDefinition{0, 2, "T+"}};
            (void)ScalarFunction("T", "0", segments);
            ADD_FAILURE() << "accepted incomplete expression";
        }
        catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string_view(error.what()).find("expressions[0]"), std::string_view::npos);
        }
    }

    TEST(ScalarFunction, ChoosesHalfOpenSegmentsAndReturnsUniqueFiniteEvents) {
        constexpr double infinity = std::numeric_limits<double>::infinity();
        const std::array segments{SegmentDefinition{-infinity, 0, "10 + 2 * 3"}, SegmentDefinition{0, 2, "t"},
                                  SegmentDefinition{2, 5, "120000"}, SegmentDefinition{8, infinity, "sqrt(t)"}};
        const ScalarFunction function("t", "-2", segments);
        EXPECT_FALSE(function.constantValue());
        EXPECT_EQ(function.evaluate(-500).value, 16);
        EXPECT_EQ(function.evaluate(0).value, 0);
        EXPECT_EQ(function.evaluate(2).value, 120000);
        EXPECT_EQ(function.evaluate(5).value, -2);
        EXPECT_EQ(function.evaluate(9).value, 3);
        EXPECT_EQ(function.evaluate(infinity).status, Status::invalidInput);
        EXPECT_EQ(std::vector<double>(function.breakpoints().begin(), function.breakpoints().end()),
                  (std::vector<double>{0, 2, 5, 8}));

        for (const auto& bad : {std::array{SegmentDefinition{0, 2, "1"}, SegmentDefinition{1, 3, "1"}},
                                std::array{SegmentDefinition{2, 3, "1"}, SegmentDefinition{0, 1, "1"}},
                                std::array{SegmentDefinition{0, 0, "1"}, SegmentDefinition{1, 2, "1"}},
                                std::array{SegmentDefinition{0, infinity, "1"}, SegmentDefinition{1, 2, "1"}},
                                std::array{SegmentDefinition{std::numeric_limits<double>::quiet_NaN(), 0, "1"},
                                           SegmentDefinition{1, 2, "1"}}}) {
            EXPECT_THROW(ScalarFunction("t", "0", bad), std::invalid_argument);
        }
    }

    TEST(ScalarFunction, PreservesNumericErrorsAndEvaluatesOnlyTheSelectedSegment) {
        EXPECT_THROW(ScalarFunction("T", "log(-1)"), std::domain_error);
        EXPECT_THROW(ScalarFunction("T", "1e308 * 1e308"), std::domain_error);
        const std::array segments{SegmentDefinition{0, 1, "log(-1)"}, SegmentDefinition{1, 2, "2"}};
        const ScalarFunction function("T", "1/(2-2)", segments);
        EXPECT_EQ(function.evaluate(0).status, Status::domain);
        EXPECT_EQ(function.evaluate(1).status, Status::ok);
        EXPECT_EQ(function.evaluate(2).status, Status::domain);
        EXPECT_EQ(ScalarFunction("T", "exp(T) + log(-1)").evaluate(1000).status, Status::nonFinite);
        EXPECT_EQ(ScalarFunction("T", "log(-1) + exp(T)").evaluate(1000).status, Status::domain);
        EXPECT_EQ(ScalarFunction("T", "0 * log(T)").evaluate(0).status, Status::domain);
        EXPECT_EQ(ScalarFunction("T", "(-2)^T").evaluate(0.5).status, Status::domain);
        EXPECT_EQ(ScalarFunction("T", "T^0").evaluate(0).status, Status::domain);
        EXPECT_EQ(ScalarFunction("T", "T^-1").evaluate(0).status, Status::domain);
    }

    TEST(ScalarFunction, GpuBatchMatchesHostAndOwnsItsProgram) {
        int count{};
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            GTEST_SKIP() << "CUDA unavailable";
        }
        const std::array segments{SegmentDefinition{0, 2, "sqrt(T) + sin(T) + exp(T)"},
                                  SegmentDefinition{2, 4, "10 + 2 * 3"}, SegmentDefinition{4, 6, "log(-1)"}};
        const auto gpu = ScalarFunction("T", "(-2)^T", segments).upload();
        const ScalarFunction host("T", "(-2)^T", segments);
        constexpr std::array inputs{-1., -0.5, 0., 1., 2., 4., 6., std::numeric_limits<double>::infinity()};
        const CudaBuffer<double> deviceInputs{std::span{inputs}};
        CudaBuffer<Result> deviceResults(inputs.size());
        gpu.evaluateBatch(deviceInputs, deviceResults);
        std::array<Result, inputs.size()> actual{};
        deviceResults.copyToHost(actual);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto expected = host.evaluate(inputs[i]);
            EXPECT_EQ(actual[i].status, expected.status);
            if (expected.status == Status::ok) {
                EXPECT_NEAR(actual[i].value, expected.value, 1e-12);
            }
        }
        const CudaBuffer<double> pinned{std::span{inputs}, PinnedMemory{}};
        EXPECT_THROW(gpu.evaluateBatch(pinned, deviceResults), std::invalid_argument);
        CudaBuffer<Result> wrong(1);
        EXPECT_THROW(gpu.evaluateBatch(deviceInputs, wrong), std::invalid_argument);

        const auto constant = ScalarFunction("T", "pi * 0 + 16").upload();
        EXPECT_EQ(constant.view().fallback.count, 0u);
        constant.evaluateBatch(deviceInputs, deviceResults);
        deviceResults.copyToHost(actual);
        EXPECT_EQ(actual.front().value, 16);
        EXPECT_EQ(actual.back().status, Status::invalidInput);
    }
} // namespace
