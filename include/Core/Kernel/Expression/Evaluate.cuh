/**
 * @file include/Core/Kernel/Expression/Evaluate.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供主机与设备共用的表达式求值。
 *
 * @details evaluate 查找输入归属的分段并选择公式。折叠常量直接返回，其余公式由
 * interpret 执行后缀指令。applyOperation 统一准备阶段的常量计算与双端求值的
 * 数值检查规则。调用只读取已准备的视图，执行使用本地操作数栈。
 */
#pragma once
#include <Core/DataStructure/Expression/Program.cuh>
#include <cmath>

#if defined(__CUDACC__)
#define EMBERFIELD_EXPRESSION_HD __host__ __device__
#else
#define EMBERFIELD_EXPRESSION_HD
#endif

namespace emberfield::expression {
    /*!
     * @brief 检查双精度数值在当前执行端是否有限。
     * @param[in] value 待检查的数值。
     * @retval true 数值有限。
     * @retval false 数值为 NaN 或正负无穷。
     */
    EMBERFIELD_EXPRESSION_HD inline bool finite(double value) {
#if defined(__CUDA_ARCH__)
        return ::isfinite(value);
#else
        return std::isfinite(value);
#endif
    }

    /*!
     * @brief 判断操作码是否消耗两个栈操作数。
     * @param[in] op 已知的操作码。
     * @retval true 操作码对应二元运算。
     * @retval false 操作码对应取值指令或一元运算。
     */
    EMBERFIELD_EXPRESSION_HD inline bool isBinary(Op op) {
        return (op >= Op::add && op <= Op::power) || op == Op::minimum || op == Op::maximum;
    }

    /*!
     * @brief 执行单个运算，并拒绝非法定义域和非有限结果。
     *
     * @details 在调用数学运算前检查除零、对非正数取自然对数、负数开平方，
     * 以及零底数配非正指数、负底数配非整数指数的情形，命中时返回 Status::domain。
     * 运算完成后检查结果是否有限，溢出等产生的非有限结果返回 Status::nonFinite。
     * 取值指令和未识别的操作码返回 Status::invalidProgram。
     *
     * 常量折叠和双端解释器共用这里的检查规则。各执行端调用自身的双精度数学函数，
     * 涉及超越函数时可出现舍入差异。正切直接使用数学库结果并检查其有限性。
     *
     * @param[in] op 待执行的一元或二元运算码。
     * @param[in] lhs 有限的左操作数或一元操作数。
     * @param[in] rhs 有限的二元运算右操作数。一元运算忽略此值。
     * @return 运算状态和有限结果。失败时 value 为零。
     */
    EMBERFIELD_EXPRESSION_HD inline Result applyOperation(Op op, double lhs, double rhs) {
        double value{};
        switch (op) {
        case Op::negate:
            value = -lhs;
            break;
        case Op::add:
            value = lhs + rhs;
            break;
        case Op::subtract:
            value = lhs - rhs;
            break;
        case Op::multiply:
            value = lhs * rhs;
            break;
        case Op::divide:
            if (rhs == 0) {
                return {Status::domain, 0};
            }
            value = lhs / rhs;
            break;
        case Op::power:
            if ((lhs == 0 && rhs <= 0) || (lhs < 0 && ::trunc(rhs) != rhs)) {
                return {Status::domain, 0};
            }
            value = ::pow(lhs, rhs);
            break;
        case Op::sine:
            value = ::sin(lhs);
            break;
        case Op::cosine:
            value = ::cos(lhs);
            break;
        case Op::tangent:
            value = ::tan(lhs);
            break;
        case Op::logarithm:
            if (lhs <= 0) {
                return {Status::domain, 0};
            }
            value = ::log(lhs);
            break;
        case Op::exponential:
            value = ::exp(lhs);
            break;
        case Op::root:
            if (lhs < 0) {
                return {Status::domain, 0};
            }
            value = ::sqrt(lhs);
            break;
        case Op::absolute:
            value = ::fabs(lhs);
            break;
        case Op::minimum:
            value = ::fmin(lhs, rhs);
            break;
        case Op::maximum:
            value = ::fmax(lhs, rhs);
            break;
        default:
            return {Status::invalidProgram, 0};
        }
        if (!finite(value)) {
            return {Status::nonFinite, 0};
        }
        return {Status::ok, value};
    }

    /*!
     * @brief 用固定容量的操作数栈执行一个非空后缀指令段。
     *
     * @details 按指令顺序推进。字面量和形参压入栈顶，一元运算原地替换栈顶，
     * 二元运算先弹出右操作数，再用运算结果覆盖左操作数。每一步都检查需要的栈容量或
     * 操作数数量。运算失败时立即传递其状态，后续指令不再执行。遍历结束时栈中须恰有
     * 一个操作数，作为此公式的输出。
     *
     * @par 开销与存储
     * 成功路径按 slice.count 线性遍历指令，临时空间为 stackCapacity 个 double。
     * 每次调用各有一份栈，调用方无需分配工作区。栈检查可报告形状错误，
     * 指令数组的地址与长度由调用方保证。
     *
     * @param[in] instructions 当前执行端可读的指令数组。
     * @param[in] slice 数组内的非空指令范围。预计算常量由 evaluate 直接处理。
     * @param[in] x 已通过有限性检查的形参值。
     * @pre 指令数组在调用期间有效，范围内的字面量均为有限值。
     * @return 唯一的栈结果，或首个数值错误、非法操作码或栈错误。失败时 value 为零。
     */
    EMBERFIELD_EXPRESSION_HD inline Result interpret(const Instruction* instructions, CodeRange slice, double x) {
        double stack[stackCapacity];
        std::size_t size = 0;
        for (std::size_t i = 0; i < slice.count; ++i) {
            const auto instruction = instructions[slice.offset + i];
            const auto op = instruction.op;
            if (op == Op::literal || op == Op::argument) {
                if (size == stackCapacity) {
                    return {Status::invalidProgram, 0};
                }
                stack[size++] = op == Op::literal ? instruction.value : x;
                continue;
            }
            const bool binary = isBinary(op);
            if (size < (binary ? 2 : 1)) {
                return {Status::invalidProgram, 0};
            }
            const double rhs = binary ? stack[--size] : 0;
            const double lhs = stack[size - 1];
            const auto result = applyOperation(op, lhs, rhs);
            if (result.status != Status::ok) {
                return result;
            }
            stack[size - 1] = result.value;
        }
        return size == 1 ? Result{Status::ok, stack[0]} : Result{Status::invalidProgram, 0};
    }

    /*!
     * @brief 按分段规则选取公式并求出标量值。
     *
     * @details 先检查输入是否有限，连常量公式也遵循该检查。随后二分定位最后一个
     * 左端点小于或等于 x 的区间。仅当 x 严格小于其右端点时选中该区间的公式；
     * 位于首段之前、末段之后或区间间隙时使用默认公式。无显式区间时直接使用默认公式。
     *
     * 选中零指令段时直接读取预计算值。否则仅解释所选公式，其余公式中的数值错误
     * 不参与本次求值。查找开销随分段数量对数增长，解释开销随实际执行的指令数线性增长。
     * 只读程序可供多个独立调用共享，例如由多个 GPU 线程分别计算不同积分点的输入。
     *
     * @param[in] program 与当前执行地址空间匹配的只读程序视图。
     * @param[in] x 本次形参值。NaN 或无穷返回 Status::invalidInput。
     * @pre 程序已准备，区间有序且互不重叠，指令范围与借用的缓冲均有效。
     * @return 所选公式的求值状态，成功时携带有限结果，失败时 value 为零。
     *
     * @see emberfield::expression::interpret
     */
    EMBERFIELD_EXPRESSION_HD inline Result evaluate(ProgramView program, double x) {
        if (!finite(x)) {
            return {Status::invalidInput, 0};
        }
        CodeRange slice = program.fallback;
        std::size_t first = 0, last = program.segmentCount;
        while (first < last) {
            const auto mid = first + (last - first) / 2;
            if (program.segments[mid].left <= x) {
                first = mid + 1;
            }
            else {
                last = mid;
            }
        }
        if (first && x < program.segments[first - 1].right) {
            slice = program.segments[first - 1].code;
        }
        if (slice.count == 0) {
            return {Status::ok, slice.constant};
        }
        return interpret(program.instructions, slice, x);
    }

} // namespace emberfield::expression

#undef EMBERFIELD_EXPRESSION_HD
