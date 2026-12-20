/**
 * @file include/Backend/Solver/LinearAlgebra/Operators.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为向量及矩阵提供线性代数表达式。
 *
 * @details 重载转发给具名运算并继承其形状、设备及存储策略。复合赋值先构造结果再替换目标分配。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/Operations.cuh>

namespace emberfield {
    /**
     * @brief 约束参与表达式重载的线性代数对象。
     * @tparam T 提供 ValueType 和同类型缩放结果的对象类型。
     */
    template <class T>
    concept LinearObject = requires(const T& value) {
        typename T::ValueType;
        requires linalg::Scalar<typename T::ValueType>;
        { linalg::scale(value, typename T::ValueType{1}) } -> std::same_as<T>;
    };

    /*!
     * @brief 计算同类型对象之和。
     *
     * @tparam Object 数据结构类型。
     *
     * @param[in] left 左值。
     *
     * @param[in] right 右值。
     * @pre 形状和设备匹配，满足 linalg::add 的限制。
     *
     * @return 沿用左策略的新对象。
     * @code{.cpp}
     * auto result = a + b;
     * @endcode
     */
    template <LinearObject Object>
    Object operator+(const Object& left, const Object& right) {
        return linalg::add(left, right);
    }

    /*!
     * @brief 计算同类型对象之差。
     * @tparam Object 数据结构类型。
     * @param[in] left 左值。
     * @param[in] right 右值。
     * @pre 同 linalg::subtract。
     * @return 沿用左策略的新对象。
     * @code{.cpp}
     * auto result = a - b;
     * @endcode
     */
    template <LinearObject Object>
    Object operator-(const Object& left, const Object& right) {
        return linalg::subtract(left, right);
    }

    /*!
     * @brief 复制一元正号对象。
     * @tparam Object 数据结构类型。
     * @param[in] value 输入。
     * @pre 外部访问已同步。
     * @return 深拷贝。
     * @code{.cpp}
     * auto copy = +a;
     * @endcode
     */
    template <LinearObject Object>
    Object operator+(const Object& value) {
        return value;
    }

    /*!
     * @brief 逐项取负。
     * @tparam Object 数据结构类型。
     * @param[in] value 输入。
     * @pre 同 linalg::scale。
     * @return 沿用输入策略的新对象。
     * @code{.cpp}
     * auto result = -a;
     * @endcode
     */
    template <LinearObject Object>
    Object operator-(const Object& value) {
        return linalg::scale(value, typename Object::ValueType{-1});
    }

    /*!
     * @brief 右乘标量。
     * @tparam Object 数据结构类型。
     * @param[in] value 输入。
     * @param[in] factor 系数。
     * @pre 同 linalg::scale。
     * @return 缩放结果。
     * @code{.cpp}
     * auto result = a * 2;
     * @endcode
     */
    template <LinearObject Object>
    Object operator*(const Object& value, typename Object::ValueType factor) {
        return linalg::scale(value, factor);
    }

    /*!
     * @brief 左乘标量。
     * @tparam Object 数据结构类型。
     * @param[in] factor 系数。
     * @param[in] value 输入。
     * @pre 同 linalg::scale。
     * @return 缩放结果。
     * @code{.cpp}
     * auto result = 2 * a;
     * @endcode
     */
    template <LinearObject Object>
    Object operator*(typename Object::ValueType factor, const Object& value) {
        return linalg::scale(value, factor);
    }

    /*!
     * @brief 除以标量。
     * @tparam Object 数据结构类型。
     * @param[in] value 输入。
     * @param[in] divisor 除数。
     * @pre 除数非零，否则抛 domain_error，其余同 linalg::scale。
     * @return 缩放结果。
     * @code{.cpp}
     * auto result = a / 2;
     * @endcode
     */
    template <LinearObject Object>
    Object operator/(const Object& value, typename Object::ValueType divisor) {
        if (divisor == typename Object::ValueType{}) {
            throw std::domain_error("Division by zero");
        }
        return linalg::scale(value, typename Object::ValueType{1} / divisor);
    }

    /*!
     * @brief 计算支持的代数乘积，向量乘向量为内积，矩阵乘法非逐项乘法。
     * @tparam Left 左类型。
     * @tparam Right 右类型。
     * @param[in] left 左对象。
     * @param[in] right 右对象。
     * @pre 存在 linalg::multiply 重载且满足其维度和设备限制。
     * @return 标量、向量或矩阵。
     * @code{.cpp}
     * auto product = matrix * vector;
     * @endcode
     */
    template <LinearObject Left, LinearObject Right>
        requires requires(const Left& left, const Right& right) { linalg::multiply(left, right); }
    auto operator*(const Left& left, const Right& right) {
        return linalg::multiply(left, right);
    }

    /*!
     * @brief 用两对象之和替换左对象。
     *
     * @details 调用加法产生独立结果，成功后才赋值。两个操作数的形状和设备须匹配。
     * 新分配生效后，先前借出的数据地址可能失效。
     *
     * @tparam Object 支持该运算的线性代数对象。
     * @param[in,out] left 被替换的左操作数。
     * @param[in] right 与左操作数同形状的右操作数。
     * @pre 外部操作已完成，输入满足具名运算的维度与设备契约。
     * @return 被替换对象的引用。
     * @note 构造新结果期间发生的异常会在赋值前传播。
     */
    template <LinearObject Object>
    Object& operator+=(Object& left, const Object& right) {
        left = left + right;
        return left;
    }

    /*!
     * @brief 用两对象之差替换左对象。
     *
     * @details 调用减法产生独立结果，成功后才赋值。两个操作数的形状和设备须匹配。
     * 新分配生效后，先前借出的数据地址可能失效。
     *
     * @tparam Object 支持该运算的线性代数对象。
     * @param[in,out] left 被替换的左操作数。
     * @param[in] right 与左操作数同形状的右操作数。
     * @pre 外部操作已完成，输入满足具名运算的维度与设备契约。
     * @return 被替换对象的引用。
     * @note 构造新结果期间发生的异常会在赋值前传播。
     */
    template <LinearObject Object>
    Object& operator-=(Object& left, const Object& right) {
        left = left - right;
        return left;
    }

    /*!
     * @brief 用缩放结果替换对象。
     *
     * @details 先计算独立缩放结果，再转移分配。 新分配生效后，先前借出的数据地址可能失效。
     *
     * @tparam Object 支持该运算的线性代数对象。
     * @param[in,out] value 被替换的对象。
     * @param[in] factor 缩放系数。
     * @pre 外部操作已完成，输入满足具名运算的维度与设备契约。
     * @return 被替换对象的引用。
     * @note 构造新结果期间发生的异常会在赋值前传播。
     */
    template <LinearObject Object>
    Object& operator*=(Object& value, typename Object::ValueType factor) {
        value = value * factor;
        return value;
    }

    /*!
     * @brief 用标量除法结果替换对象。
     *
     * @details 先检查除数，再按其倒数缩放，成功后才赋值。 新分配生效后，先前借出的数据地址可能失效。
     *
     * @tparam Object 支持该运算的线性代数对象。
     * @param[in,out] value 被替换的对象。
     * @param[in] divisor 非零除数。
     * @pre 外部操作已完成，输入满足具名运算的维度与设备契约。
     * @return 被替换对象的引用。
     * @throws std::domain_error 除数为零。
     * @note 构造新结果期间发生的异常会在赋值前传播。
     */
    template <LinearObject Object>
    Object& operator/=(Object& value, typename Object::ValueType divisor) {
        value = value / divisor;
        return value;
    }

    /*!
     * @brief 用代数乘积替换左矩阵。
     *
     * @details 只有乘积返回同一对象类型时该重载才参与匹配。先构造乘积再赋值，左矩阵的列数可随结果改变。
     * 新分配生效后，先前借出的数据地址可能失效。
     *
     * @tparam Object 支持该运算的线性代数对象。
     * @param[in,out] left 被替换的左矩阵。
     * @param[in] right 与左矩阵内维匹配的右矩阵。
     * @pre 外部操作已完成，输入满足具名运算的维度与设备契约。
     * @return 被替换对象的引用。
     * @note 构造新结果期间发生的异常会在赋值前传播。
     */
    template <LinearObject Object>
        requires requires(const Object& left, const Object& right) {
            { linalg::multiply(left, right) } -> std::same_as<Object>;
        }
    Object& operator*=(Object& left, const Object& right) {
        left = left * right;
        return left;
    }
} // namespace emberfield
