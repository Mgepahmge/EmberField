/**
 * @file include/Core/DataStructure/Case/ScalarField.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 表示算例的常量及已准备的表达式。
 *
 * @details
 * 共享字段表示供材料、体热源和边界使用。全域常量可以直接读取，时刻取值由热传导算法执行。
 */
#pragma once
#include <Core/DataStructure/Expression/Program.cuh>
#include <variant>

/**
 * @brief 物理参数值及独立时间求值。
 */
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::ConstantScalar
     * @brief 保存一个与时间无关的物理值，默认值为零，单位由使用字段决定。
     */
    struct ConstantScalar {
        double value_{}; //!< 常量值。
    };

    /**
     * @brief 表示直接给定的常量或带源定义的已编译表达式。
     *
     * @details 形参及返回值的单位由使用位置决定。体热源和边界参数的形参是绝对物理时间，
     * 材料物性的形参是绝对温度。表达式与常量均按值持有。
     * PreparedFunction 同时保存源定义和程序，复制标量场时两者一并复制。
     * 标量场可在读取配置后独立保存，调用方通过对应物理定义检查单位和取值范围。
     */
    using ScalarField = std::variant<ConstantScalar, expression::PreparedFunction>;

    /*!
     * @brief 提取直接给定或折叠得到的全域常量。
     *
     * @details 直接读取 ConstantScalar 或查询 PreparedFunction 的折叠结果。
     * 查询不执行指令。具有显式分段的表达式一律保留其分段语义，即使各段数值相同。
     *
     * @param[in] field 标量场。
     * @return 按值返回直接给定的常量或无分段的折叠常量。仍需执行公式或变体无值时返回空。
     * 直接给定常量的有限性和物理范围由调用方检查。
     */
    [[nodiscard]] inline std::optional<double> scalarConstant(const ScalarField& field) noexcept {
        if (const auto* constant = std::get_if<ConstantScalar>(&field)) {
            return constant->value_;
        }
        if (const auto* function = std::get_if<expression::PreparedFunction>(&field)) {
            return function->constantValue();
        }
        return std::nullopt;
    }

    /*!
     * @brief 在无需形参的计算路径中读取有限常量。
     *
     * @details 通过 scalarConstant 取得参数并检查有限性。适用于已通过定义校验的稳态工况和
     * 其他常量入口。具体字段的符号或单位约束由定义层处理。
     * @param[in] field 已提供全域常量的标量场。
     * @return 常量数值，单位由字段决定。
     * @throws std::invalid_argument 字段没有全域常量或数值非有限。
     */
    [[nodiscard]] double evaluate(const ScalarField& field);
} // namespace emberfield::problem
