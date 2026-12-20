/**
 * @file include/Core/Algorithms/Expression/Compile.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 解析标量表达式并准备分段求值程序。
 *
 * @details 本文件提供算法层的主机准备入口。compile 将默认公式和显式分段转换为
 * 后缀指令或预计算数值，校验分段的不变量，并提取可供上层调度使用的有限端点。
 * 返回的 Program 自行持有全部数据，可供主机求值或由调用方上传到设备。
 * compileFunction 适用于需要同时保留原文本和程序的场景，例如算例读写往返。
 *
 * @see emberfield::expression::Program
 */
#pragma once
#include <Core/DataStructure/Expression/Program.cuh>
#include <span>

namespace emberfield::expression {
    /*!
     * @brief 验证分段定义并将全部公式转换成可执行程序。
     *
     * @details 先检查形参名并准备默认公式，随后按输入顺序检查每个区间并准备对应公式。
     * 成功时收集所有有限端点，去除相邻区间共享的端点，供调用方识别公式可能切换的位置。
     * 输入的字符串视图和分段数组只在本次调用中借用。
     *
     * @par 表达式语法
     * 支持十进制实数字面量（可带科学计数指数）、形参、常数 pi 和 e、括号、一元正负号、
     * 二元加减乘除及乘方 ^。乘方右结合且优先于左侧的一元符号，因此 2^3^2 等于
     * 2^(3^2)，-2^2 等于 -(2^2)。同级的加减和乘除分别按从左到右结合。
     * 一元函数包括 sin、cos、tan、log、exp、sqrt 和 abs，二元函数包括 min 和 max。
     * log 使用自然底数，三角函数的实参按弧度解释。
     *
     * @par 指令生成与常量折叠
     * PEGTL 解析时先记录操作数，再追加对应运算指令。折叠过程按该顺序跟踪操作数子树，
     * 仅当全部操作数已知且原运算成功得到有限结果时，才以一条常量指令替换该子树。
     * 整条公式折叠为单个常量时，使用零指令 CodeRange。无法成功折叠的数值运算保留原有
     * 指令和执行顺序，命中相应公式时再报告首个失败。无显式分段且默认公式不依赖形参时，
     * 默认公式是唯一执行路径，此时常量求值失败会直接终止准备。
     *
     * @par 容量与失败
     * 单条公式最多 maxExpressionBytes 字节，递归语法匹配受 maxNesting 约束。
     * 对仍需解释执行的公式，按折叠后的指令模拟栈深，要求峰值不超过 stackCapacity。
     * 准备过程在局部 Program 中构建结果，失败时没有部分程序返回，输入保持只读。
     *
     * @param[in] argument 非空且仅由 ASCII 字母组成的形参名，区分大小写，不可与内置名称重名。
     * @param[in] fallback 有限输入未落入显式区间时使用的非空公式。无分段时用于全部有限输入。
     * @param[in] segments 按左端点递增、互不重叠的左闭右开区间及其公式，允许相邻或留空隙。
     * 仅首段左端点可为负无穷，仅末段右端点可为正无穷，每段须满足左端点小于右端点。
     * @return 独立持有指令、区间、默认公式及有限端点的主机 Program。
     * @throws std::invalid_argument 形参、区间、语法、字面量或表达式容量违反约束。
     * @throws std::domain_error 无显式分段且默认公式为常量，但其中存在定义域错误或非有限中间结果。
     *
     * @see emberfield::expression::evaluate
     */
    Program compile(std::string_view argument, std::string_view fallback, std::span<const SegmentDefinition> segments);

    /*!
     * @brief 编译分段函数并保留用于回写的源定义。
     *
     * @details 先按源定义的顺序生成借用各段文本的临时 SegmentDefinition 数组，再调用
     * compile。该入口统一检查形参、区间、公式语法和容量，并生成折叠后的指令、
     * 默认公式及有限断点。程序准备成功后，将输入定义移入结果，保留原形参、区间和公式。
     *
     * @par 所有权与失败
     * 输入按值传递。调用方可传入现有定义的副本，也可移交即将用完的定义。临时字符串视图
     * 仅在编译期间使用。返回对象独立拥有输入文本和生成的程序，供重复求值或按原公式回写。
     * 若编译抛出异常，本次调用的局部数据随异常展开释放，无部分结果返回。
     *
     * @param[in] definition 拥有形参名、必填默认公式及可选有序分段的定义，遵循 compile 的语法和区间约束。
     * @return 一一对应的源定义及主机程序。
     * @throws std::invalid_argument 形参、公式、区间或容量违反 compile 的约束。
     * @throws std::domain_error 无显式分段且默认公式不依赖形参，但常量求值失败。
     *
     * @see emberfield::expression::compile
     * @see emberfield::expression::PreparedFunction
     */
    PreparedFunction compileFunction(FunctionDefinition definition);
} // namespace emberfield::expression
