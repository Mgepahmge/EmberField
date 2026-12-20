/**
 * @file include/Backend/Solver/LinearAlgebra/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供按值返回的向量、稠密矩阵及 CSR 运算。
 *
 * @details
 * 接口完成形状与设备检查、输入暂存及结果策略恢复。稀疏缩放沿用原结构，稀疏加法、转置和乘积按各自需要准备规范索引。
 */
#pragma once
#include <Core/Algorithms/Solver/CanonicalCsr.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/DenseMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Sparse/CsrFactory.cuh>
#include <Core/Operators/Utilities.cuh>
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <utility>

/**
 * @brief 提供线性代数具名运算及可复用执行上下文。
 *
 * @details 具名运算返回独立的向量、矩阵或主机标量。调度以输入所属的 CUDA 设备为准。
 * 稠密数组采用行主序。CSR 加法、转置与稀疏乘积在内部使用 32 位结构索引，即使公开类型使用 64 位索引。
 * 需要对同一矩阵反复执行计算时，可构造 IterationContext 并复用已分配输出。
 *
 * @par 使用示例
 * @code{.cpp}
 * #include <Backend/Solver/LinearAlgebra/Operations.cuh>
 * #include <vector>
 *
 * std::vector<double> combineProducts() {
 *     const double coefficients[]{2.0, -1.0, 0.0, 3.0};
 *     const double data[]{4.0, 1.0};
 *     emberfield::DenseMatrix<double> input(2, 2, emberfield::PinnedMemory{});
 *     input.copyFromHost(coefficients);
 *     const emberfield::Vector<double> vector(data, emberfield::PinnedMemory{});
 *     const auto product = emberfield::linalg::multiply(input, vector);
 *     const auto combined = emberfield::linalg::axpy(0.5, vector, product);
 *     std::vector<double> result(combined.size());
 *     combined.copyToHost(result);
 *     return result;
 * }
 * @endcode
 */
namespace emberfield::linalg {
    namespace detail {

        /*!
         * @brief 构造指定形状的空 CSR 模式。
         *
         * @details 零行零列时使用默认空表示。其余形状用全零行偏移构建空模式。
         *
         * @tparam T 元素的实数精度，支持 float 和 double。
         * @tparam I CSR 的有符号索引类型。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] strategy 目标内存策略。
         * @pre 输入的外部写入已完成。
         * @return 保持形状和内存策略的零条目矩阵。
         * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
         * @note 传输、分配和数学库异常向调用方传播。
         */
        template <Scalar T, CsrIndex I>
        CsrMatrix<T, I> emptySparse(std::size_t rows, std::size_t columns, MemoryStrategy strategy) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::emptySparse", emberfield::NvtxColor::Cyan);
            if (rows == 0 && columns == 0) {
                CsrMatrix<T, I> result;
                result.changeMemoryType(strategy);
                return result;
            }
            if (!std::in_range<I>(rows) || !std::in_range<I>(columns)) {
                throw std::length_error("CSR size exceeds index range");
            }
            const std::vector<I> offsets(rows + 1, 0);
            return CsrMatrix<T, I>(rows, columns, offsets, {}, {}, strategy);
        }

        /*!
         * @brief 将主机库结果重建为目标索引和存储策略的 CSR。
         *
         * @details 按输出索引类型建立主机偏移与列索引，再交给 CSR 构造器验证和复制。
         *
         * @tparam T 元素的实数精度，支持 float 和 double。
         * @tparam I CSR 的有符号索引类型。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] data 已有的主机偏移、列索引和数值。
         * @param[in] strategy 目标内存策略。
         * @pre 输入的外部写入已完成。
         * @return 独立持有重建数据的 CSR。
         * @throws std::invalid_argument 恢复后的 CSR 数组不满足结构约束。
         * @note 传输、分配和数学库异常向调用方传播。
         */
        template <Scalar T, CsrIndex I>
        CsrMatrix<T, I> restoreSparse(std::size_t rows, std::size_t columns, const SparseHostData<T>& data,
                                      MemoryStrategy strategy) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::detail::restoreSparse", emberfield::NvtxColor::Cyan);
            const std::vector<I> offsets(data.offsets_.begin(), data.offsets_.end());
            const std::vector<I> indices(data.columns_.begin(), data.columns_.end());
            return CsrMatrix<T, I>(rows, columns, offsets, indices, data.values_, strategy);
        }
    } // namespace detail

    /*!
     * @brief 按给定系数缩放向量。
     *
     * @details 分配全局设备结果，复制输入后做连续数组缩放。零元素时跳过库运算。返回前将结果转换回输入的存储策略。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] vector 待缩放的向量。
     * @param[in] factor 乘到每个元素上的因子。
     * @pre 输入的外部写入已完成。
     * @return 沿用输入策略并独立拥有存储的向量。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    Vector<T> scale(const Vector<T>& vector, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/Vector", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(vector.size());
        detail::OperationScope scope(vector.deviceId());
        Vector<T> result(vector.size());
        result.copyDataFrom(vector);
        if (count) {
            detail::blasScale(count, factor, result.deviceData());
        }
        result.changeMemoryType(vector.memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算 x + beta*y。
     *
     * @details
     * 把左操作数复制到新分配的全局存储，暂存右操作数并执行线性组合。零元素时跳过计算，最后按左操作数的策略返回。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] x 左向量。
     * @param[in] y 右向量，形状与左操作数一致。
     * @param[in] beta 施加于第二个操作数的系数，默认 1。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的结果，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    Vector<T> add(const Vector<T>& x, const Vector<T>& y, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/Vector", emberfield::NvtxColor::Cyan);
        if (x.size() != y.size()) {
            throw std::invalid_argument("Vector sizes must match");
        }
        const int count = operators::detail::librarySize(x.size());
        detail::OperationScope scope(detail::commonDevice({x.deviceId(), y.deviceId()}));
        Vector<T> result(x.size());
        result.copyDataFrom(x);
        if (count) {
            auto input = detail::deviceCopy<T>(y);
            detail::blasAxpy(count, beta, input.deviceData(), result.deviceData());
        }
        result.changeMemoryType(x.memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算两个同形状向量的差。
     *
     * @details 使用右系数为 -1 的加法路径，继承其设备与容量检查。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] x 左向量。
     * @param[in] y 右向量，形状与左操作数一致。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的差，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    Vector<T> subtract(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/Vector", emberfield::NvtxColor::Cyan);
        return add(x, y, T{-1});
    }

    /*!
     * @brief 按值计算 alpha*x + y。
     *
     * @details 复用以 y 为左操作数的加法。结果分配和内存策略由 y 决定。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] alpha x 的缩放系数。
     * @param[in] x 等长源向量。
     * @param[in] y 提供未缩放项的向量。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 独立拥有线性组合的新向量。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    Vector<T> axpy(std::type_identity_t<T> alpha, const Vector<T>& x, const Vector<T>& y) {
        return add(y, x, alpha);
    }

    /*!
     * @brief 计算实数向量内积。
     *
     * @details 校验等长输入及设备，在全局设备副本上计算。空向量内积为零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] x 左向量。
     * @param[in] y 同长度的右向量。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 主机上的内积值。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    T dot(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::dot/Vector", emberfield::NvtxColor::Cyan);
        if (x.size() != y.size()) {
            throw std::invalid_argument("Vector sizes must match");
        }
        const int count = operators::detail::librarySize(x.size());
        detail::OperationScope scope(detail::commonDevice({x.deviceId(), y.deviceId()}));
        if (!count) {
            return T{};
        }
        auto left = detail::deviceCopy<T>(x), right = detail::deviceCopy<T>(y);
        return detail::blasDot(count, left.deviceData(), right.deviceData());
    }

    /*!
     * @brief 计算实数向量内积。
     *
     * @details 转发给 dot，沿用相同形状、设备和计数规则。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] x 左向量。
     * @param[in] y 同长度的右向量。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 主机上的内积值。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    T multiply(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/Vector", emberfield::NvtxColor::Cyan);
        return dot(x, y);
    }

    /*!
     * @brief 求向量二范数。
     *
     * @details 在所属设备复制为全局存储，再执行库规约。空向量返回零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] vector 待规约向量。
     * @pre 输入的外部写入已完成。
     * @return 主机标量，等于平方和的平方根。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    T norm2(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::norm2/Vector", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(vector.size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(vector.deviceId());
        auto input = detail::deviceCopy<T>(vector);
        return detail::blasNorm(count, input.deviceData(), false);
    }

    /*!
     * @brief 求向量一范数。
     *
     * @details 在所属设备复制为全局存储，再执行库规约。空向量返回零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] vector 待规约向量。
     * @pre 输入的外部写入已完成。
     * @return 主机标量，等于分量绝对值之和。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    T norm1(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::norm1/Vector", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(vector.size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(vector.deviceId());
        auto input = detail::deviceCopy<T>(vector);
        return detail::blasNorm(count, input.deviceData(), true);
    }

    /*!
     * @brief 按给定系数缩放稠密矩阵。
     *
     * @details 分配全局设备结果，复制输入后做连续数组缩放。零元素时跳过库运算。返回前将结果转换回输入的存储策略。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] matrix 待缩放的稠密矩阵。
     * @param[in] factor 乘到每个元素上的因子。
     * @pre 输入的外部写入已完成。
     * @return 沿用输入策略并独立拥有存储的稠密矩阵。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    DenseMatrix<T> scale(const DenseMatrix<T>& matrix, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(matrix.values().size());
        detail::OperationScope scope(matrix.values().deviceId());
        DenseMatrix<T> result(matrix.rowCount(), matrix.columnCount());
        result.copyValuesFrom(matrix.values());
        if (count) {
            detail::blasScale(count, factor, result.deviceData());
        }
        result.changeMemoryType(matrix.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算 a + beta*b。
     *
     * @details
     * 把左操作数复制到新分配的全局存储，暂存右操作数并执行线性组合。零元素时跳过计算，最后按左操作数的策略返回。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] a 左稠密矩阵。
     * @param[in] b 右稠密矩阵，形状与左操作数一致。
     * @param[in] beta 施加于第二个操作数的系数，默认 1。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的结果，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    DenseMatrix<T> add(const DenseMatrix<T>& a, const DenseMatrix<T>& b, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (a.rowCount() != b.rowCount() || a.columnCount() != b.columnCount()) {
            throw std::invalid_argument("Dense matrix shapes must match");
        }
        const int count = operators::detail::librarySize(a.values().size());
        detail::OperationScope scope(detail::commonDevice({a.values().deviceId(), b.values().deviceId()}));
        DenseMatrix<T> result(a.rowCount(), a.columnCount());
        result.copyValuesFrom(a.values());
        if (count) {
            auto input = detail::deviceCopy(b.values());
            detail::blasAxpy(count, beta, input.deviceData(), result.deviceData());
        }
        result.changeMemoryType(a.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算两个同形状稠密矩阵的差。
     *
     * @details 使用右系数为 -1 的加法路径，继承其设备与容量检查。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] a 左稠密矩阵。
     * @param[in] b 右稠密矩阵，形状与左操作数一致。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的差，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    DenseMatrix<T> subtract(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/DenseMatrix", emberfield::NvtxColor::Cyan);
        return add(a, b, T{-1});
    }

    /*!
     * @brief 转置稠密矩阵。
     *
     * @details 复制到全局设备缓冲，再按输出形状写入行主序结果。任一维为零时只构造互换维度后的结果。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] matrix 待转置矩阵。
     * @pre 输入的外部写入已完成。
     * @return 维度互换、沿用原存储策略的新矩阵。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    DenseMatrix<T> transpose(const DenseMatrix<T>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::transpose/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int rows = operators::detail::librarySize(matrix.rowCount()),
                  columns = operators::detail::librarySize(matrix.columnCount());
        detail::OperationScope scope(matrix.values().deviceId());
        DenseMatrix<T> result(matrix.columnCount(), matrix.rowCount());
        if (rows && columns) {
            auto input = detail::deviceCopy(matrix.values());
            detail::blasTranspose(rows, columns, input.deviceData(), result.deviceData());
        }
        result.changeMemoryType(matrix.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算稠密矩阵与向量的乘积。
     *
     * @details 在共同设备上建立输入副本并执行行主序矩阵向量乘法。零内维时清零结果，零行时返回空向量。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] matrix 左矩阵。
     * @param[in] vector 右向量，长度等于矩阵列数。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 长度为矩阵行数、采用矩阵存储策略的新向量。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    Vector<T> multiply(const DenseMatrix<T>& matrix, const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (matrix.columnCount() != vector.size()) {
            throw std::invalid_argument("Matrix-vector inner dimensions must match");
        }
        const int rows = operators::detail::librarySize(matrix.rowCount()),
                  columns = operators::detail::librarySize(matrix.columnCount());
        detail::OperationScope scope(detail::commonDevice({matrix.values().deviceId(), vector.deviceId()}));
        Vector<T> result(matrix.rowCount());
        if (rows && columns) {
            auto a = detail::deviceCopy(matrix.values()), x = detail::deviceCopy<T>(vector);
            detail::blasGemv(rows, columns, a.deviceData(), x.deviceData(), result.deviceData());
        }
        else {
            detail::zero(result.deviceData(), result.size());
        }
        result.changeMemoryType(matrix.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算两个稠密矩阵的代数乘积。
     *
     * @details 分配行主序结果，非零尺寸时将两个操作数暂存到设备全局内存并调用矩阵乘法。维度含零时清零结果缓冲区。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵，行数等于左矩阵列数。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 形状为左行数乘右列数，采用左矩阵策略的新矩阵。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    DenseMatrix<T> multiply(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (a.columnCount() != b.rowCount()) {
            throw std::invalid_argument("Matrix inner dimensions must match");
        }
        const int rows = operators::detail::librarySize(a.rowCount()),
                  columns = operators::detail::librarySize(b.columnCount()),
                  inner = operators::detail::librarySize(a.columnCount());
        detail::OperationScope scope(detail::commonDevice({a.values().deviceId(), b.values().deviceId()}));
        DenseMatrix<T> result(a.rowCount(), b.columnCount());
        if (rows && columns && inner) {
            auto left = detail::deviceCopy(a.values()), right = detail::deviceCopy(b.values());
            detail::blasGemm(rows, columns, inner, left.deviceData(), right.deviceData(), result.deviceData());
        }
        else {
            detail::zero(result.deviceData(), result.values().size());
        }
        result.changeMemoryType(a.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 求稠密矩阵的 Frobenius 范数。
     *
     * @details 在连续设备副本上计算所有元素的二范数。零元素矩阵返回零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @param[in] matrix 待规约矩阵。
     * @pre 输入的外部写入已完成。
     * @return 主机上的 Frobenius 范数。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T>
    T frobeniusNorm(const DenseMatrix<T>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::frobeniusNorm/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(matrix.values().size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(matrix.values().deviceId());
        auto input = detail::deviceCopy(matrix.values());
        return detail::blasNorm(count, input.deviceData(), false);
    }

    /*!
     * @brief 按给定系数缩放CSR 矩阵。
     *
     * @details 复制原 CSR 并缩放单独暂存的系数，再经主机将它们写入结果。条目顺序、重复坐标及显式零均沿用原结构。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] matrix 待缩放的CSR 矩阵。
     * @param[in] factor 乘到每个元素上的因子。
     * @pre 输入的外部写入已完成。
     * @return 沿用输入策略并独立拥有存储的CSR 矩阵。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> scale(const CsrMatrix<T, I>& matrix, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/CsrMatrix", emberfield::NvtxColor::Cyan);
        const int count = operators::detail::librarySize(matrix.nonZeroCount());
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        auto result = matrix;
        if (count) {
            auto input = detail::deviceCopy(matrix.values());
            detail::blasScale(count, factor, input.deviceData());
            result.copyValuesFromHost(detail::hostCopy(input));
        }
        return result;
    }

    /*!
     * @brief 计算CSR矩阵与向量的乘积。
     *
     * @details 在共同设备上规范化 CSR 并复制输入向量，使用稀疏库乘法。零存储条目路径清零已分配结果。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] matrix 左矩阵。
     * @param[in] vector 右向量，长度等于矩阵列数。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 长度为矩阵行数、采用矩阵存储策略的新向量。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    Vector<T> multiply(const CsrMatrix<T, I>& matrix, const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (matrix.columnCount() != vector.size()) {
            throw std::invalid_argument("Sparse matrix-vector inner dimensions must match");
        }
        detail::OperationScope scope(detail::commonDevice({matrix.rowOffsets().deviceId(), vector.deviceId()}));
        Vector<T> result(matrix.rowCount());
        if (matrix.nonZeroCount()) {
            auto a = detail::canonical<I>(matrix);
            auto x = detail::deviceCopy<T>(vector);
            detail::sparseMv(a, x.deviceData(), result.deviceData());
        }
        else {
            detail::zero(result.deviceData(), result.size());
        }
        result.changeMemoryType(matrix.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算 CSR 与稠密矩阵的乘积。
     *
     * @details 在共同设备规范化左矩阵并暂存右矩阵，以行主序写入独立结果。左矩阵无条目或右矩阵无列时直接清零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] matrix 左 CSR。
     * @param[in] dense 行主序右矩阵，行数等于左矩阵列数。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 形状为左行数乘右列数、采用左矩阵策略的稠密结果。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    DenseMatrix<T> multiply(const CsrMatrix<T, I>& matrix, const DenseMatrix<T>& dense) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (matrix.columnCount() != dense.rowCount()) {
            throw std::invalid_argument("Sparse-dense inner dimensions must match");
        }
        detail::OperationScope scope(detail::commonDevice({matrix.rowOffsets().deviceId(), dense.values().deviceId()}));
        DenseMatrix<T> result(matrix.rowCount(), dense.columnCount());
        if (matrix.nonZeroCount() && dense.columnCount()) {
            auto a = detail::canonical<I>(matrix);
            auto b = detail::deviceCopy(dense.values());
            detail::sparseMm(a, dense.columnCount(), b.deviceData(), result.deviceData());
        }
        else {
            detail::zero(result.deviceData(), result.values().size());
        }
        result.changeMemoryType(matrix.values().memoryStrategy());
        return result;
    }

    /*!
     * @brief 计算 a + beta*b。
     *
     * @details 核对形状和库索引范围，分别规范化两个输入，再调用库按坐标合并。主机结果恢复成 I 类型的
     * CSR。两端均无存储条目时，直接构造同形状空模式。加法还受归并前两侧规范条目数之和的 32 位上限约束。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] a 左CSR 矩阵。
     * @param[in] b 右CSR 矩阵，形状与左操作数一致。
     * @param[in] beta 施加于第二个操作数的系数，默认 1。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的结果，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> add(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (a.rowCount() != b.rowCount() || a.columnCount() != b.columnCount()) {
            throw std::invalid_argument("CSR shapes must match");
        }
        operators::detail::librarySize(a.rowCount());
        operators::detail::librarySize(a.columnCount());
        operators::detail::librarySize(a.nonZeroCount());
        operators::detail::librarySize(b.nonZeroCount());
        detail::OperationScope scope(detail::commonDevice({a.rowOffsets().deviceId(), b.rowOffsets().deviceId()}));
        if (!a.nonZeroCount() && !b.nonZeroCount()) {
            return detail::emptySparse<T, I>(a.rowCount(), a.columnCount(), a.values().memoryStrategy());
        }
        auto left = detail::canonical<int>(a), right = detail::canonical<int>(b);
        const auto output = detail::sparseAdd(left, right, beta);
        return detail::restoreSparse<T, I>(a.rowCount(), a.columnCount(), output, a.values().memoryStrategy());
    }

    /*!
     * @brief 计算两个同形状CSR 矩阵的差。
     *
     * @details 使用右系数为 -1 的加法路径，继承其设备与容量检查。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] a 左CSR 矩阵。
     * @param[in] b 右CSR 矩阵，形状与左操作数一致。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 拥有独立存储的差，策略沿用左操作数。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> subtract(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/CsrMatrix", emberfield::NvtxColor::Cyan);
        return add(a, b, T{-1});
    }

    /*!
     * @brief 转置CSR矩阵。
     *
     * @details 将非空模式转为 32 位规范 CSR，转换库结果的索引类型和内存策略。零条目路径构造互换行列数的空模式。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] matrix 待转置矩阵。
     * @pre 输入的外部写入已完成。
     * @return 维度互换、沿用原存储策略的新矩阵。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> transpose(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::transpose/CsrMatrix", emberfield::NvtxColor::Cyan);
        operators::detail::librarySize(matrix.rowCount());
        operators::detail::librarySize(matrix.columnCount());
        operators::detail::librarySize(matrix.nonZeroCount());
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        if (!matrix.nonZeroCount()) {
            return detail::emptySparse<T, I>(matrix.columnCount(), matrix.rowCount(), matrix.values().memoryStrategy());
        }
        auto input = detail::canonical<int>(matrix);
        return detail::restoreSparse<T, I>(matrix.columnCount(), matrix.rowCount(), detail::sparseTranspose(input),
                                           matrix.values().memoryStrategy());
    }

    /*!
     * @brief 计算两个CSR矩阵的代数乘积。
     *
     * @details 任一输入无条目时构造规定形状的空模式。其余情形分别准备 32 位规范
     * CSR，委托库完成乘积及输出模式构建，再将主机返回数据恢复为 I 索引和左操作数的内存策略。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵，行数等于左矩阵列数。
     * @pre 输入的外部写入已完成。非空分配的设备编号须一致。
     * @return 形状为左行数乘右列数，采用左矩阵策略的新矩阵。
     * @throws std::invalid_argument 输入形状或设备不相容。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> multiply(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (a.columnCount() != b.rowCount()) {
            throw std::invalid_argument("Sparse matrix inner dimensions must match");
        }
        operators::detail::librarySize(a.rowCount());
        operators::detail::librarySize(a.columnCount());
        operators::detail::librarySize(b.columnCount());
        operators::detail::librarySize(a.nonZeroCount());
        operators::detail::librarySize(b.nonZeroCount());
        detail::OperationScope scope(detail::commonDevice({a.rowOffsets().deviceId(), b.rowOffsets().deviceId()}));
        if (!a.nonZeroCount() || !b.nonZeroCount()) {
            return detail::emptySparse<T, I>(a.rowCount(), b.columnCount(), a.values().memoryStrategy());
        }
        auto left = detail::canonical<int>(a), right = detail::canonical<int>(b);
        return detail::restoreSparse<T, I>(a.rowCount(), b.columnCount(), detail::sparseGemm(left, right),
                                           a.values().memoryStrategy());
    }

    /*!
     * @brief 求CSR矩阵的 Frobenius 范数。
     *
     * @details 先按坐标归并重复条目，再计算规范数组的二范数。无存储条目时返回零。
     *
     * @tparam T 元素的实数精度，支持 float 和 double。
     * @tparam I CSR 的有符号索引类型。
     * @param[in] matrix 待规约矩阵。
     * @pre 输入的外部写入已完成。
     * @return 主机上的 Frobenius 范数。
     * @throws std::length_error 所需元素数或矩阵尺寸超出相关运算的表示范围。
     * @note 传输、分配和数学库异常向调用方传播。
     */
    template <Scalar T, CsrIndex I>
    T frobeniusNorm(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::frobeniusNorm/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (!matrix.nonZeroCount()) {
            return T{};
        }
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        auto input = detail::canonical<I>(matrix);
        return detail::blasNorm(operators::detail::librarySize(input.nonZeroCount()), input.deviceValues(), false);
    }
} // namespace emberfield::linalg
