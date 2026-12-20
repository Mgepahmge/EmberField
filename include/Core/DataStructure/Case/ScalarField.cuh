/**
 * @file include/Core/DataStructure/Case/ScalarField.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 表示常量、分段线性及保持前值的时变标量场。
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
     * @brief 保存一个与时间无关的物理值，默认值为零，单位由使用字段决定。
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
     * @brief 持有按绝对物理时间排列的分段标量场。
     *
     * @details 每个节点保存秒数和相应物理值。节点均须有限，时间严格递增。
     * 默认线性插值至少需要两个点。Previous 只要求至少一个点，
     * 在表节点处立即采用该节点值，因此内部跳变具有右连续语义。
     * 域外默认报告错误，Hold 使用距离求值时间最近的端点值。
     * 节点数组由值对象持有，可在多个求值时刻复用。
     *
     * @code{.cpp}
     * ScalarField field = TimeTableScalar{{{0.0, 300.0}, {2.0, 340.0}}, TimeInterpolation::Linear};
     * validateScalarField(field);
     * const double temperature = evaluate(field, 0.5);
     * // temperature 为 310 K。
     * @endcode
     */
    struct TimeTableScalar {
        std::vector<std::array<double, 2>> points_; //!< 绝对时间秒数与物理值，时间严格递增。
        TimeInterpolation interpolation_{TimeInterpolation::Linear}; //!< 线性或右连续保持。
        TimeOutside outside_{TimeOutside::Error}; //!< 默认禁止外推。
    };

    using ScalarField = std::variant<ConstantScalar, TimeTableScalar>; //!< 封闭场变体。
    /*!
     * @brief 校验常量值或时间表的结构及有限性。
     *
     * @details 常量只检查数值有限。时间表先检查插值和域外策略是否合法，
     * 以及节点数是否满足插值方式要求，再顺序检查节点时间和数值有限，
     * 最后确认时间严格递增。时间表检查为 O(N)。物理量范围和实际求值区间由使用方另行验证。
     *
     * @param[in] field 待验证的标量场。
     * @throws std::invalid_argument 常量非有限、时间表策略或节点数非法、节点非有限或时间未严格递增。
     */
    void validateScalarField(const ScalarField& field);
    /*!
     * @brief 读取有限常量场的物理值。
     * @param[in] field 待求值的常量场。
     * @return 常量数值，单位由使用字段决定。
     * @throws std::invalid_argument 输入为时间表或常量非有限。
     */
    [[nodiscard]] double evaluate(const ScalarField& field);
    /*!
     * @brief 在指定绝对物理时间求值。
     *
     * @details 先检查时间有限。常量返回其固定值。时间表在闭区间外
     * 根据策略抛出异常或保持最近端点。区间内通过二分查找定位第一个严格晚于求值时间的节点。
     * 正好命中节点时返回该点的值，Previous 在节点之间使用左端点值。
     *
     * @par 线性路径
     * 以相邻两节点时间计算插值比例。时间差溢出时先将三个时间除以二再作差。
     * 将比例裁到 [0,1] 后使用 std::lerp 插值，检查结果有限。
     * 已验证的表可反复求值，单次定位成本为 O(log N)。
     *
     * @param[in] field 已通过结构校验的标量场。
     * @param[in] time 有限的绝对物理时刻，单位 s。
     * @return 本时刻的物理值，单位由使用字段确定。
     * @throws std::invalid_argument 时间或常量非有限，或时间表为空。
     * @throws std::out_of_range 域外求值且策略为 Error。
     * @throws std::overflow_error 插值结果非有限。
     */
    [[nodiscard]] double evaluate(const ScalarField& field, double time);
    /*!
     * @brief 按联合分段检查两个标量场在指定时间窗内的一致性。
     *
     * @details 先验证两个场，再收集闭区间端点和两份时间表中严格位于区间内的节点。
     * 临时节点排序并去重。逐点比较两个场的实际值，再在严格晚于起点的检查点比较左极限。
     * 对 Previous 的内部节点，左极限取上一节点值。其他情况使用该点的求值结果。
     * 这样既检查线性分段端点，也覆盖保持前值产生的跃迁。相等采用 double 精确比较，
     * 遇到首个差异即返回 false。零宽窗口只比较该时刻取值。
     *
     * @param[in] left 左侧标量场。
     * @param[in] right 右侧标量场。
     * @param[in] start 比较起点，单位 s。
     * @param[in] end 比较终点，单位 s，须不早于 start。
     * @return 所有被检查的值和左极限均相等时为 true。
     * @throws std::invalid_argument 标量场结构非法，或区间端点非有限或逆序。
     * @throws std::out_of_range 按 Error 策略求值时，检查点落在相应的时间表定义域外。
     * @throws std::overflow_error 求值时得到非有限插值结果。
     */
    [[nodiscard]] bool equivalentFields(const ScalarField& left, const ScalarField& right, double start, double end);
} // namespace emberfield::problem
