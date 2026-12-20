/**
 * @file include/Core/DataStructure/Expression/Program.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义标量表达式的主机程序及设备借用表示。
 *
 * @details Program 持有准备后的指令、分段和有限端点。ProgramView 以指针、数量和按值保存的
 * 默认公式描述真正参与求值的数据。两种执行端使用同一指令格式和 Result，调用方负责为
 * 相应地址空间准备存储，并在整个求值期间维持其有效性。
 */
#pragma once
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <vector>

/**
 * @namespace emberfield::expression
 * @brief 提供标量表达式的主机准备、共享数据表示及双端求值。
 *
 * @details 准备入口将带单一形参的分段函数转换为后缀指令或预计算常量。
 * 求值端接收已准备的只读视图，按输入选择公式，再返回数值和状态。
 * 热物性、载荷等参数的物理单位、变量绑定及可接受取值由调用方定义。
 */
namespace emberfield::expression {
    /**
     * @enum Op
     * @brief 标识后缀指令中的取值与数值运算。
     *
     * @details literal 和 argument 各压入一个操作数。一元运算原地替换栈顶；
     * 二元运算先取栈顶作为右操作数，再以结果替换其下方的左操作数。
     */
    enum class Op {
        literal, //!< 压入指令携带的有限字面量。
        argument, //!< 压入本次调用的形参值。
        negate, //!< 对操作数取相反数。
        add, //!< 左右操作数相加。
        subtract, //!< 左操作数减去右操作数。
        multiply, //!< 左右操作数相乘。
        divide, //!< 左操作数除以右操作数。
        power, //!< 以左操作数为底、右操作数为指数求幂。
        sine, //!< 求弧度实参的正弦。
        cosine, //!< 求弧度实参的余弦。
        tangent, //!< 求弧度实参的正切。
        logarithm, //!< 求自然对数。
        exponential, //!< 求自然指数。
        root, //!< 求非负实数平方根。
        absolute, //!< 求绝对值。
        minimum, //!< 取两个操作数的较小值。
        maximum //!< 取两个操作数的较大值。
    };
    /**
     * @struct Instruction
     * @brief 存放一个操作码和可选的字面量。
     */
    struct Instruction {
        Op op; //!< 取值或运算类型。
        double value; //!< literal 指令使用的实数值。
    };
    /**
     * @struct CodeRange
     * @brief 定位程序中的指令段或保存直接返回的常量。
     *
     * @details count 为正时，offset 和 count 共同指定从共享指令数组借用的连续范围，
     * 范围必须完整落在数组内。count 为零时仅使用有限的 constant，无需求值栈，
     * 也无需解引用指令数组。
     */
    struct CodeRange {
        std::size_t offset; //!< 首条指令的下标。
        std::size_t count; //!< 指令数，零表示直接返回常量。
        double constant; //!< 零指令段的预计算值。
    };
    /**
     * @struct Segment
     * @brief 关联左闭右开区间和对应指令。
     *
     * @details 同一程序中的分段按左端点递增且互不重叠。相邻区间共用端点时，
     * 该值只命中后段。区间间隙由 ProgramView 中的默认公式覆盖。
     */
    struct Segment {
        double left; //!< 包含的左端点。
        double right; //!< 排除的右端点。
        CodeRange code; //!< 本段的可执行表示。
    };
    /**
     * @struct ProgramView
     * @brief 借用同一地址空间中已验证的表达式程序。
     *
     * @details 视图可按值传入主机求值函数或 CUDA kernel。复制视图只复制指针和元数据。
     * 主机调用要求底层数组在主机可访问，设备调用要求这些地址可由执行设备访问。
     * 调用方须在全部读操作结束前保持存储有效且只读。重新分配主机数组或释放设备内存前，
     * 应结束使用原视图的求值操作。
     *
     * @par 布局约束
     * 所有 CodeRange 的偏移均相对于同一个 instructions 数组。若全部公式均已折叠为
     * 常量，instructions 可为空。segments 仅在 segmentCount 为零时允许为空。
     * 视图没有指令数组长度，构造视图时应使用准备结果及其完整数组。
     *
     * @par 使用示例
     * 假设 program 是 compile 返回的主机程序，且已包含用于求值的公式。
     * @code{.cpp}
     * const emberfield::expression::ProgramView view{
     *     program.instructions.data(),
     *     program.segments.data(),
     *     program.segments.size(),
     *     program.fallback
     * };
     * const auto result = emberfield::expression::evaluate(view, 300.0);
     * if (result.status == emberfield::expression::Status::ok) {
     *     const double value = result.value;
     *     // 在主机上使用本次求值结果。
     * }
     * @endcode
     * 示例中的 program 及其数组须保持有效，直至 evaluate 返回。
     */
    struct ProgramView {
        const Instruction* instructions; //!< 指令数组，可在无指令时为空。
        const Segment* segments; //!< 按左端点排序的分段，可为空。
        std::size_t segmentCount; //!< 分段数量。
        CodeRange fallback; //!< 未命中分段时执行的默认表达式。
    };
    /**
     * @enum Status
     * @brief 表示一次求值的数值状态。
     *
     * @details 求值先验证输入，再按选中公式的执行顺序报告首个错误。
     * 批量求值时每个输入独立获得一个状态。
     */
    enum class Status {
        ok, //!< 求值成功。
        invalidInput, //!< 形参值非有限。
        domain, //!< 运算不满足定义域。
        nonFinite, //!< 运算产生非有限结果。
        invalidProgram //!< 操作码无效，或操作数栈溢出、下溢、终态错误。
    };
    /**
     * @struct Result
     * @brief 保存可在主机和设备之间传输的求值结果。
     */
    struct Result {
        Status status; //!< 求值状态。
        double value; //!< 成功时的结果，失败时为零。
    };
    /**
     * @struct SegmentDefinition
     * @brief 描述一条从左端点包含到右端点排除的公式。
     */
    struct SegmentDefinition {
        double left; //!< 左端点。
        double right; //!< 右端点。
        std::string_view expression; //!< 在准备调用内借用的公式文本。
    };
    /**
     * @struct Program
     * @brief 持有已解析程序及其调度元数据的主机存储。
     *
     * @details compile 返回此类型。默认公式和所有显式分段共享连续的指令数组，
     * 各公式用偏移与长度引用自身的指令。公式折叠为有限常量时，数值直接保存在
     * 对应的 CodeRange 中。源文本只在准备阶段使用，结果持有求值所需的全部数据。
     *
     * @par 端点与调度
     * events 保存显式分段的全部有限端点，严格递增。相邻区间共用的端点只出现一次，
     * 区间间隙的两个有限边界各自保留。该数组表示公式可能发生切换的位置，
     * 端点是否连续由各段公式决定。无显式分段时 events 为空。
     *
     * @par 存储与借用
     * 复制 Program 会复制主机数组，移动可转移其存储。求值期间应保持已准备的内容只读，
     * 并由调用方管理 ProgramView 的借用周期。设备调用需要复制指令与分段数组，
     * 在设备视图中使用相应的设备地址。events 只供主机调度，无需求值时上传。
     *
     * @see emberfield::expression::ProgramView
     * @see emberfield::expression::compile
     */
    struct Program {
        std::vector<Instruction> instructions; //!< 各表达式的连续指令。
        std::vector<Segment> segments; //!< 有序、非重叠的分段。
        std::vector<double> events; //!< 唯一的递增有限端点。
        CodeRange fallback; //!< 默认表达式的可执行表示。
    };
    inline constexpr std::size_t stackCapacity = 32; //!< 求值栈的操作数容量。
    inline constexpr std::size_t maxExpressionBytes = 1024; //!< 每条表达式的文本字节上限。
    inline constexpr std::size_t maxNesting = 64; //!< 递归语法匹配的深度上限。
    static_assert(std::is_trivially_copyable_v<Instruction> && std::is_trivially_copyable_v<Segment> &&
                  std::is_trivially_copyable_v<ProgramView> && std::is_trivial_v<Result>);
} // namespace emberfield::expression
