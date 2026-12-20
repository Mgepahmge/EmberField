/**
 * @file include/Core/Algorithms/Thermal/ScalarField.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供瞬态热源和边界的标量取值接口。
 *
 * @details evaluate 从准备好的标量场取得指定时刻的数值。sampleTimeField 在此基础上
 * 检查字段要求的物理范围，并为求值错误附加工况标识、参数名和取样时刻。
 */
#pragma once
#include <Core/DataStructure/Case/ScalarField.cuh>

namespace emberfield::problem {
    /*!
     * @brief 在指定绝对物理时刻计算标量场。
     *
     * @details 先检查时刻是否有限，再查询全域常量。直接给定或已经折叠的常量经过有限性
     * 检查后返回。需要执行公式时，借用已准备程序的指令和分段数组建立主机视图。
     * 求值器按左闭右开区间选择公式，区间间隙和区间之外使用默认式。恰逢相邻区间的
     * 公共端点时采用后一段。
     *
     * @par 执行与失败
     * 主机解释器只执行命中的公式，使用调用内的操作数栈。常量查询为常数开销，
     * 分段查找开销随区间数对数增长，解释开销随实际执行的指令数线性增长。
     * 表达式求值的错误状态转换为异常，输入场保持只读。物理范围检查可由 sampleTimeField 完成。
     *
     * @param[in] field 已通过定义校验的标量场。
     * @param[in] time 有限的绝对物理时刻，单位 s。
     * @return 本时刻的有限数值，单位由使用字段决定。
     * @throws std::invalid_argument 时间或直接给定的常量非有限。
     * @throws std::domain_error 当前公式求值失败或产生非有限结果。
     *
     * @see emberfield::expression::evaluate
     */
    [[nodiscard]] double evaluate(const ScalarField& field, double time);

    /*!
     * @brief 取样并附加工况身份和时间，供故障定位。
     *
     * @details 先通过 evaluate 计算当前时刻的值，再按 nonnegative 检查符号。
     * 规定温度、环境温度和换热系数允许零并要求非负。体热源和外向热流允许带符号值，
     * 使用默认的符号策略。温度采用绝对温标。字段名和工况标识仅在报告定义域错误时使用，
     * 两个字符串视图由调用方持有，借用截至本次调用返回。
     *
     * @par 使用示例
     * @code{.cpp}
     * const emberfield::problem::ScalarField ambient =
     *     emberfield::expression::compileFunction({"t", "300 - 2*t", {}});
     * const double temperature =
     *     emberfield::problem::sampleTimeField(ambient, 1.5, "cooling", "ambientTemperature", true);
     * // temperature 为 297 K。
     * @endcode
     *
     * @param[in] field 已准备的标量场。
     * @param[in] time 绝对物理时刻，单位 s。
     * @param[in] id 工况标识。
     * @param[in] parameter 参数字段名。
     * @param[in] nonnegative 是否要求结果非负。
     * @return 通过检查的数值。
     * @throws std::domain_error 公式求值失败、结果非有限或违反非负约束，消息包含工况、字段及时刻。
     * @throws std::invalid_argument 时间或直接给定的常量非有限。
     */
    [[nodiscard]] double sampleTimeField(const ScalarField& field, double time, std::string_view id,
                                         std::string_view parameter, bool nonnegative = false);
} // namespace emberfield::problem
