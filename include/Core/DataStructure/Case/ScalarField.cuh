/**
 * @file include/Core/DataStructure/Case/ScalarField.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 表示常量和分段线性的时变标量场。
 *
 * @details
 * 类型保存常量值或按时间排列的采样点。求值和比较入口规定插值区间、边界语义及比较窗口，供载荷和规定温度准备复用。
 */
#pragma once
#include <array>
#include <variant>
#include <vector>

/**
 * @brief 物理参数值及独立时间求值。
 */
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::ConstantScalar
     * @brief 有限常量，单位由使用位置决定。
     * @code
     * ConstantScalar c{300};
     * @endcode
     */
    struct ConstantScalar {
        double value_{}; //!< 常量值。
    };
    /**
     * @enum TimeInterpolation
     * @brief 时间区间内的插值方式。
     */
    enum class TimeInterpolation {
        Linear, //!< 相邻节点间线性插值。
        Previous //!< 使用前一时间节点的值。
    };
    /**
     * @enum TimeOutside
     * @brief 时间表区间外策略。
     */
    enum class TimeOutside {
        Error, //!< 时间表范围外报错。
        Hold //!< 沿用最近端点的值。
    };
    /**
     * @struct emberfield::problem::TimeTableScalar
     * @brief 拥有严格有序时间节点的分段函数。
     * @code
     * TimeTableScalar t{{{0,300},{1,400}},TimeInterpolation::Linear};
     * @endcode
     */
    struct TimeTableScalar {
        std::vector<std::array<double, 2>> points_; //!< 绝对时间秒数与物理值，时间严格递增。
        TimeInterpolation interpolation_{TimeInterpolation::Linear}; //!< 线性或右连续保持。
        TimeOutside outside_{TimeOutside::Error}; //!< 默认禁止外推。
    };
    using ScalarField = std::variant<ConstantScalar, TimeTableScalar>; //!< 封闭场变体。
    /*!
     * @brief 验证场结构，无物理单位判断。
     * @param[in] field 借用场。
     * @pre 无。
     * @note 无返回值；非法结构或非有限值抛invalid_argument。
     * @code
     * validateScalarField(field);
     * @endcode
     */
    void validateScalarField(const ScalarField& field);
    /*!
     * @brief 求值常量场。
     * @param[in] field 借用场。
     * @pre 必须为常量且有限。
     * @return 标量；时间场或非法数值抛invalid_argument。
     * @code
     * auto k=evaluate(field);
     * @endcode
     */
    [[nodiscard]] double evaluate(const ScalarField& field);
    /*!
     * @brief 在绝对物理时间求值。
     * @param[in] field 已验证场。
     * @param[in] time 有限秒数。
     * @pre field已通过validateScalarField且调用期间不变。
     * @return 有限标量；非法时间invalid_argument，区间外out_of_range。
     * @code
     * auto value=evaluate(field,0.5);
     * @endcode
     */
    [[nodiscard]] double evaluate(const ScalarField& field, double time);
    /*!
     * @brief 检查两条已验证曲线在闭区间内相等（包括节点左右极限）。
     * @param[in] left 左场。
     * @param[in] right 右场。
     * @param[in] start 起点。
     * @param[in] end 终点。
     * @pre 曲线覆盖区间且start<=end。
     * @return 相等返回true，无分配以外副作用。
     * @code
     * bool same=equivalentFields(a,b,0,10);
     * @endcode
     */
    [[nodiscard]] bool equivalentFields(const ScalarField& left, const ScalarField& right, double start, double end);
} // namespace emberfield::problem
