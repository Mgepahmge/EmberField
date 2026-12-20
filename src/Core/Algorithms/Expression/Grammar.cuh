/**
 * @file src/Core/Algorithms/Expression/Grammar.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 声明 PEGTL 标量语法及后缀指令生成规则。
 *
 * @details 本文件是 compile 的主机侧内部头文件。语法规则识别表达式的嵌套、优先级、
 * 结合方向和调用实参。PEGTL 动作在匹配过程中生成后缀指令，供后续常量折叠和栈深
 * 检查使用。每次解析使用独立的 State。
 */
#pragma once
#include <Core/Operators/Expression/Evaluate.cuh>
#include <charconv>
#include <numbers>
#include <string_view>
#include <tao/pegtl.hpp>
#include <tao/pegtl/contrib/limit_depth.hpp>

/**
 * @namespace emberfield::expression::detail
 * @brief 封装 PEGTL 规则、符号解析和指令生成动作。
 *
 * @details 从低到高依次匹配加减、乘除、一元符号、幂和基本项。加减和乘除规则
 * 匹配连续的右操作数，一条右操作数匹配完成时追加对应指令，得到左结合的结果。
 * 幂的右操作数递归匹配 unary，使幂右结合，并允许 2^-3 这样的带符号指数。
 * 函数调用先用前瞻确认标识符后是左括号，再记录函数和实参；解析完整个调用后才生成运算指令。
 */
namespace emberfield::expression::detail {
    namespace peg = tao::pegtl;
    using namespace peg;
    template <char C>
    using token = pad<one<C>, ascii::space>;
    struct expression;
    struct unary;

    struct identifier : plus<ascii::alpha> {};

    struct exponent : seq<one<'e', 'E'>, opt<one<'+', '-'>>, plus<ascii::digit>> {};

    struct number
        : seq<sor<seq<plus<ascii::digit>, opt<one<'.'>, star<ascii::digit>>>, seq<one<'.'>, plus<ascii::digit>>>,
              opt<exponent>> {};

    struct callName : identifier {};

    struct argumentSeparator : token<','> {};

    struct call : if_must<at<seq<pad<identifier, ascii::space>, token<'('>>>, pad<callName, ascii::space>, token<'('>,
                          expression, opt<if_must<argumentSeparator, expression>>, token<')'>> {};

    struct symbol : identifier {};

    struct primary
        : sor<if_must<token<'('>, expression, token<')'>>, call, pad<number, ascii::space>, pad<symbol, ascii::space>> {
    };

    struct raised : if_must<token<'^'>, unary> {};

    struct power : seq<primary, opt<raised>> {};

    struct negative : if_must<token<'-'>, unary> {};

    struct unary : sor<negative, if_must<token<'+'>, unary>, power> {};

    struct mul : if_must<token<'*'>, unary> {};

    struct div : if_must<token<'/'>, unary> {};

    struct product : seq<unary, star<sor<mul, div>>> {};

    struct add : if_must<token<'+'>, product> {};

    struct sub : if_must<token<'-'>, product> {};

    struct expression : seq<product, star<sor<add, sub>>> {};

    struct grammar : must<pad<expression, ascii::space>, eof> {};

    /**
     * @struct Function
     * @brief 将一个保留函数名映射到运算码及固定实参数量。
     */
    struct Function {
        std::string_view name; //!< 区分大小写的内置名称。
        Op op; //!< 完成调用匹配时追加的后缀运算码。
        int arity; //!< 要求的实参数量，取 1 或 2。
    };

    constexpr Function functions[]{{"sin", Op::sine, 1},      {"cos", Op::cosine, 1},      {"tan", Op::tangent, 1},
                                   {"log", Op::logarithm, 1}, {"exp", Op::exponential, 1}, {"sqrt", Op::root, 1},
                                   {"abs", Op::absolute, 1},  {"min", Op::minimum, 2},     {"max", Op::maximum, 2}};

    /**
     * @struct State
     * @brief 保存一次 PEGTL 匹配的形参及指令生成状态。
     *
     * @details PEGTL 动作顺序写入 code。字面量和符号在命中时直接入列，运算动作在
     * 操作数完成匹配后追加，使结果可由操作数栈顺序解释。嵌套函数调用在 calls 中按
     * 后进先出管理。匹配失败时可留有部分指令和未闭合的调用记录，由准备过程随本状态丢弃。
     */
    struct State {
        std::string_view argument; //!< 借用的形参名，用于识别唯一可变符号。
        std::vector<Instruction> code; //!< 正在生成的后缀指令，尚未进行常量折叠。

        /**
         * @struct Call
         * @brief 记录一个正在匹配的函数调用。
         */
        struct Call {
            const Function* function; //!< 借用的内置函数表项。
            int arity; //!< 已计入的实参数量。识别逗号时递增。
        };

        std::vector<Call> calls; //!< 未闭合的调用，栈顶对应当前最内层调用。
    };

    template <class Rule>
    struct Action : nothing<Rule> {};

    template <>
    struct Action<expression> : limit_depth<maxNesting> {};

    template <>
    struct Action<unary> : limit_depth<maxNesting> {};

    /**
     * @struct Emit
     * @brief 在规则完整匹配后追加固定操作码。
     * @tparam Operation 操作数匹配完成后应输出的运算码。
     */
    template <Op Operation>
    struct Emit {
        /*!
         * @brief 将运算指令追加到已生成的操作数指令之后。
         * @param[in,out] state 本次匹配状态，向其指令数组末尾追加一项。
         */
        static void apply0(State& state) { state.code.push_back({Operation}); }
    };

    template <>
    struct Action<raised> : Emit<Op::power> {};

    template <>
    struct Action<negative> : Emit<Op::negate> {};

    template <>
    struct Action<mul> : Emit<Op::multiply> {};

    template <>
    struct Action<div> : Emit<Op::divide> {};

    template <>
    struct Action<add> : Emit<Op::add> {};

    template <>
    struct Action<sub> : Emit<Op::subtract> {};

    template <>
    struct Action<number> {
        /*!
         * @brief 将字面量转换为有限双精度数并追加取值指令。
         * @param[in] in PEGTL 匹配到的数字文本。
         * @param[in,out] state 接收字面量指令的匹配状态。
         * @throws tao::pegtl::parse_error 数字超出转换范围、未完整转换或结果非有限。
         */
        static void apply(const auto& in, State& state) {
            const auto text = in.string_view();
            double value{};
            const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
            if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !finite(value)) {
                throw parse_error("invalid number", in);
            }
            state.code.push_back({Op::literal, value});
        }
    };

    template <>
    struct Action<symbol> {
        /*!
         * @brief 将形参或保留常数转换为取值指令。
         * @param[in] in 已匹配的标识符。
         * @param[in,out] state 提供形参名并接收生成的指令。
         * @throws tao::pegtl::parse_error 标识符既不是形参也不是内置常数。
         */
        static void apply(const auto& in, State& state) {
            const auto name = in.string_view();
            if (name == state.argument) {
                state.code.push_back({Op::argument});
            }
            else if (name == "pi") {
                state.code.push_back({Op::literal, std::numbers::pi});
            }
            else if (name == "e") {
                state.code.push_back({Op::literal, std::numbers::e});
            }
            else {
                throw parse_error("unknown symbol", in);
            }
        }
    };

    template <>
    struct Action<callName> {
        /*!
         * @brief 查找内置函数并压入待完成的调用。
         * @param[in] in 前瞻已确认后续为左括号的标识符。
         * @param[in,out] state 接收新的函数调用记录。
         * @throws tao::pegtl::parse_error 内置函数表中找不到该名称。
         */
        static void apply(const auto& in, State& state) {
            for (const auto& function : functions) {
                if (function.name == in.string_view()) {
                    state.calls.push_back({&function, 1});
                    return;
                }
            }
            throw parse_error("unknown function", in);
        }
    };

    template <>
    struct Action<argumentSeparator> {
        /*!
         * @brief 为当前最内层函数计入逗号后必须出现的实参。
         * @param[in,out] state 已有活动调用的匹配状态。
         */
        static void apply0(State& state) { ++state.calls.back().arity; }
    };

    template <>
    struct Action<call> {
        /*!
         * @brief 校验已闭合调用的实参数量并生成运算指令。
         * @param[in] in 已匹配的完整调用，用于为参数错误提供源位置。
         * @param[in,out] state 弹出最内层调用记录，实参数量正确时追加运算码。
         * @throws tao::pegtl::parse_error 实参数量与内置函数声明不一致。
         */
        static void apply(const auto& in, State& state) {
            const auto [function, arity] = state.calls.back();
            state.calls.pop_back();
            if (function->arity != arity) {
                throw parse_error("wrong arity", in);
            }
            state.code.push_back({function->op});
        }
    };
} // namespace emberfield::expression::detail
