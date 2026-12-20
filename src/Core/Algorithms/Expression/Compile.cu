/**
 * @file src/Core/Algorithms/Expression/Compile.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备表达式指令、折叠常量并校验分段。
 */
#include <Core/Algorithms/Expression/Compile.cuh>
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include "Grammar.cuh"

namespace emberfield::expression {
    namespace {
        std::size_t stackDepth(const std::vector<Instruction>& code) {
            std::size_t depth = 0;
            std::size_t maximum = 0;
            for (const auto& item : code) {
                const auto op = item.op;
                const bool push = op == Op::literal || op == Op::argument;
                const bool binary = isBinary(op);
                if (!push && depth < (binary ? 2 : 1)) {
                    throw std::invalid_argument("invalid operand stack");
                }
                if (push) {
                    ++depth;
                }
                if (binary) {
                    --depth;
                }
                if (depth > maximum) {
                    maximum = depth;
                }
            }
            if (depth != 1) {
                throw std::invalid_argument("invalid expression stack");
            }
            return maximum;
        }

        std::vector<Instruction> foldConstants(const std::vector<Instruction>& code) {
            struct Operand {
                std::size_t begin;
                std::optional<double> constant;
            };
            std::vector<Instruction> output;
            std::vector<Operand> operands;
            output.reserve(code.size());
            operands.reserve(stackDepth(code));
            for (const auto& instruction : code) {
                const auto op = instruction.op;
                if (op == Op::literal || op == Op::argument) {
                    operands.push_back(
                        {output.size(), op == Op::literal ? std::optional{instruction.value} : std::nullopt});
                    output.push_back(instruction);
                    continue;
                }

                const auto rhs = isBinary(op) ? operands.back().constant : std::optional{0.0};
                if (isBinary(op)) {
                    operands.pop_back();
                }
                auto& lhs = operands.back();
                if (lhs.constant && rhs) {
                    const auto result = applyOperation(op, *lhs.constant, *rhs);
                    if (result.status == Status::ok) {
                        output.resize(lhs.begin);
                        output.push_back({Op::literal, result.value});
                        lhs.constant = result.value;
                        continue;
                    }
                }
                // 保留出错运算及其顺序，由实际选中的指令段报告错误。
                output.push_back(instruction);
                lhs.constant.reset();
            }
            return output;
        }


        CodeRange append(Program& program, std::string_view argument, std::string_view text, const std::string& field,
                         bool alwaysUsed) {
            if (text.empty() || text.size() > maxExpressionBytes) {
                throw std::invalid_argument(field + ": empty or oversized expression");
            }
            detail::peg::memory_input input(text.data(), text.size(), field);
            detail::State state{argument, {}, {}};
            try {
                detail::peg::parse<detail::grammar, detail::Action>(input, state);
            }
            catch (const detail::peg::parse_error& error) {
                throw std::invalid_argument(error.what());
            }
            auto code = foldConstants(state.code);
            if (code.size() == 1 && code.front().op == Op::literal) {
                return {0, 0, code.front().value};
            }
            if (alwaysUsed && std::none_of(code.begin(), code.end(), [](const Instruction& instruction) {
                    return instruction.op == Op::argument;
                })) {
                throw std::domain_error(field + ": constant expression has no finite real value");
            }
            if (stackDepth(code) > stackCapacity) {
                throw std::invalid_argument(field + ": expression exceeds operand stack capacity");
            }
            const CodeRange range{program.instructions.size(), code.size(), 0};
            program.instructions.insert(program.instructions.end(), code.begin(), code.end());
            return range;
        }

        void addEvent(std::vector<double>& events, double endpoint) {
            if (finite(endpoint) && (events.empty() || endpoint != events.back())) {
                events.push_back(endpoint);
            }
        }
    } // namespace

    Program compile(std::string_view argument, std::string_view fallback, std::span<const SegmentDefinition> segments) {
        constexpr std::string_view letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        if (argument.empty() || argument.find_first_not_of(letters) != std::string_view::npos || argument == "pi" ||
            argument == "e" ||
            std::any_of(std::begin(detail::functions), std::end(detail::functions),
                        [argument](const detail::Function& function) { return argument == function.name; })) {
            throw std::invalid_argument("argument: expected an unreserved ASCII alphabetic name");
        }
        Program program{};
        program.fallback = append(program, argument, fallback, "default", segments.empty());
        program.segments.reserve(segments.size());
        const double infinity = std::numeric_limits<double>::infinity();
        double previous = -infinity;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& segment = segments[i];
            const auto indexed = "[" + std::to_string(i) + "]";
            if (!(segment.left < segment.right) || segment.left < previous ||
                (!finite(segment.left) && !(i == 0 && segment.left == -infinity)) ||
                (!finite(segment.right) && !(i + 1 == segments.size() && segment.right == infinity))) {
                throw std::invalid_argument("intervals" + indexed + ": expected an ordered non-overlapping interval");
            }
            const auto code = append(program, argument, segment.expression, "expressions" + indexed, false);
            program.segments.push_back({segment.left, segment.right, code});
            addEvent(program.events, segment.left);
            addEvent(program.events, segment.right);
            previous = segment.right;
        }
        return program;
    }

    PreparedFunction compileFunction(FunctionDefinition definition) {
        std::vector<SegmentDefinition> segments;
        segments.reserve(definition.segments.size());
        for (const auto& segment : definition.segments) {
            segments.push_back({segment.left, segment.right, segment.expression});
        }
        PreparedFunction result;
        result.program_ = compile(definition.argument, definition.fallback, segments);
        result.definition_ = std::move(definition);
        return result;
    }
} // namespace emberfield::expression
