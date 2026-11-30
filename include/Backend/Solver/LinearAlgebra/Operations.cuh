/**
 * @file include/Backend/Solver/LinearAlgebra/Operations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组织向量、稠密和 CSR 矩阵的高层线性代数调用。
 *
 * @details 对公开输入验证形状和设备，按原内存策略准备或复制结果。需要时先把 CSR 规范化，再交给 Core
 * 的稀疏运算；兼容库接口的结构索引范围。
 *
 * 按值返回接口生成独立结果。原地接口写入调用者既有对象；相关别名及同步规则随操作说明。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CsrFactory.cuh>
#include <Core/Algorithms/Solver/CanonicalCsr.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/DenseMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Utilities.cuh>
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <utility>

/**
 * @brief 封装由 cuBLAS 与 cuSPARSE 执行的基础线性代数运算。
 */
namespace emberfield::linalg {
    namespace detail {
        using operators::detail::librarySize;

        /*!
         * @brief 构造空稀疏结果，保留形状与策略。
         * @tparam T 精度。
         * @tparam I 索引类型。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] strategy 策略。
         * @pre 尺寸可表示。
         * @return 空 CSR。
         * @code{.cpp}
         * auto result = emptySparse<double, int>(2, 3, GlobalMemory{});
         * @endcode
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
         * @brief 将库的主机 CSR 结果恢复为目标索引与策略。
         * @tparam T 精度。
         * @tparam I 目标索引。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] data 主机结果。
         * @param[in] strategy 策略。
         * @pre 尺寸合法。
         * @return CSR 结果。
         * @code{.cpp}
         * auto result = restoreSparse<double, long>(2, 3, data, GlobalMemory{});
         * @endcode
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
     * @brief 计算向量缩放。
     *
     * @details
     将输入内容复制到独立的设备向量，再对副本逐项乘以因子。乘法只作用于副本，原有向量和已借出的视图仍指向原数据。
     *
     * 空向量直接保留零长度。返回前按输入的内存策略组织结果，调用者可以继续按原有策略使用它。
     *
     * @throws std::length_error 元素数无法用计算库的整数尺寸表示。
     *
     * @tparam T float 或 double。
     *
     * @param[in] vector 输入。
     *
     * @param[in] factor 系数。
     * @pre 外部异步访问已结束，元素数不超过 INT_MAX。
     *
     * @return 沿用输入策略的新向量。
     * @code{.cpp}
     * auto result = emberfield::linalg::scale(vector, 2.0);
     * @endcode
     */
    template <Scalar T>
    Vector<T> scale(const Vector<T>& vector, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/Vector", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(vector.size());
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
     * @details 按元素计算 x 加 beta 倍的 y。先复制左向量，再向设备副本累加缩放后的右向量，以保持两个输入可继续使用。
     *
     * 元素长度不一致时立即报错。结果采用左向量的内存策略；调用时两个输入可引用同一向量，例如计算 x 加其自身。
     *
     * @throws std::invalid_argument 输入长度或设备不相容。
     *
     * @tparam T 浮点精度。
     * @param[in] x 左向量。
     * @param[in] y 右向量。
     * @param[in] beta 右系数。
     * @pre 长度和设备一致，外部访问已同步，尺寸不超过 INT_MAX。
     * @return 沿用 x 策略的新向量。
     * @code{.cpp}
     * auto result = emberfield::linalg::add(x, y);
     * @endcode
     */
    template <Scalar T>
    Vector<T> add(const Vector<T>& x, const Vector<T>& y, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/Vector", emberfield::NvtxColor::Cyan);
        if (x.size() != y.size()) {
            throw std::invalid_argument("Vector sizes must match");
        }
        const int count = detail::librarySize(x.size());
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
     * @brief 计算向量差。
     *
     * @details 将右向量的加权系数取负一，复用加法入口得到 x 减 y。结果独立存放，左右向量可继续作为后续计算的输入。
     *
     * 空输入得到空结果，内存策略来自左向量。求解后复核残差时，可用它将右端与矩阵向量积相减。
     *
     * @pre 两向量长度相同，设备相容，元素数不超过 INT_MAX，外部异步访问已经结束。
     * @throws std::invalid_argument 输入长度或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] x 左向量。
     * @param[in] y 右向量。
     * @return 沿用 x 策略的新向量。
     * @code{.cpp}
     * auto result = emberfield::linalg::subtract(x, y);
     * @endcode
     */
    template <Scalar T>
    Vector<T> subtract(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/Vector", emberfield::NvtxColor::Cyan);
        return add(x, y, T{-1});
    }
    /*!
     * @brief 计算 alpha*x+y。
     *
     * @details 以 y 为基准复制一个结果向量，再向其中累加 alpha 倍的 x。结果采用 y 的内存策略。
     *
     * 这是返回值形式，适合独立组合向量。迭代算法需要复用已分配的设备工作向量时，可直接借用相应原地算子。
     *
     * @pre 两向量长度相同，设备相容，元素数不超过 INT_MAX，外部异步访问已经结束。
     * @throws std::invalid_argument 输入长度或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] alpha 系数。
     * @param[in] x 输入。
     * @param[in] y 输入。
     * @return 沿用 y 策略的新向量，输入不改变。
     * @code{.cpp}
     * auto result = emberfield::linalg::axpy(2.0, x, y);
     * @endcode
     */
    template <Scalar T>
    Vector<T> axpy(std::type_identity_t<T> alpha, const Vector<T>& x, const Vector<T>& y) {
        return add(y, x, alpha);
    }
    /*!
     * @brief 计算实数内积。
     *
     * @details 核对长度和设备，将输入准备为设备向量后归约对应元素的乘积，返回主机标量。实数输入直接相乘。
     *
     * 空向量的内积为零。该接口返回时标量可直接读取，适合构造投影系数或检验向量之间的关系。
     *
     * @throws std::invalid_argument 输入长度或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] x 左向量。
     * @param[in] y 右向量。
     * @pre 长度和设备一致，外部访问已同步，尺寸不超过 INT_MAX。
     * @return 内积，空向量为 0。
     * @code{.cpp}
     * auto value = emberfield::linalg::dot(x, y);
     * @endcode
     */
    template <Scalar T>
    T dot(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::dot/Vector", emberfield::NvtxColor::Cyan);
        if (x.size() != y.size()) {
            throw std::invalid_argument("Vector sizes must match");
        }
        const int count = detail::librarySize(x.size());
        detail::OperationScope scope(detail::commonDevice({x.deviceId(), y.deviceId()}));
        if (!count) {
            return T{};
        }
        auto left = detail::deviceCopy<T>(x), right = detail::deviceCopy<T>(y);
        return detail::blasDot(count, left.deviceData(), right.deviceData());
    }
    /*!
     * @brief 以向量乘法表示实数内积。
     *
     * @details 向量与向量相乘表示实数内积，直接沿用 dot 的归约、空输入语义和设备约束。返回对应元素乘积的和。
     *
     * 可用返回的主机标量构造投影系数，或检查一个方向与残差的内积。
     *
     * @pre 两向量长度相同，设备相容，元素数不超过 INT_MAX，外部异步访问已经结束。
     *
     * @tparam T 精度。
     * @param[in] x 左向量。
     * @param[in] y 右向量。
     * @return 内积标量。
     * @code{.cpp}
     * auto value = emberfield::linalg::multiply(x, y);
     * @endcode
     */
    template <Scalar T>
    T multiply(const Vector<T>& x, const Vector<T>& y) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/Vector", emberfield::NvtxColor::Cyan);
        return dot(x, y);
    }
    /*!
     * @brief 计算向量二范数。
     *
     * @details 将向量准备为设备输入，使用库归约计算欧几里得长度。调用方取得的标量位于主机，可用于与绝对或相对容差比较。
     *
     * 零长度向量返回零且不发起求和，原输入和内存策略仍由调用者持有。
     *
     * @tparam T 精度。
     * @param[in] vector 输入。
     * @pre 外部访问已同步，尺寸不超过 INT_MAX。
     * @return 二范数，空向量为 0。
     * @code{.cpp}
     * auto value = emberfield::linalg::norm2(vector);
     * @endcode
     */
    template <Scalar T>
    T norm2(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::norm2/Vector", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(vector.size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(vector.deviceId());
        auto input = detail::deviceCopy<T>(vector);
        return detail::blasNorm(count, input.deviceData(), false);
    }
    /*!
     * @brief 计算向量一范数（绝对值之和）。
     *
     * @details 归约每个元素的绝对值，正负元素的贡献均计入范数。设备库完成计算后返回可直接读取的主机标量。
     *
     * 空向量为零。可用此入口衡量多个自由度误差的总绝对量。
     *
     * @pre 元素数不超过 INT_MAX，外部异步访问已经结束。
     *
     * @tparam T 精度。
     * @param[in] vector 输入。
     * @return 一范数，空向量为 0。
     * @code{.cpp}
     * auto value = emberfield::linalg::norm1(vector);
     * @endcode
     */
    template <Scalar T>
    T norm1(const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::norm1/Vector", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(vector.size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(vector.deviceId());
        auto input = detail::deviceCopy<T>(vector);
        return detail::blasNorm(count, input.deviceData(), true);
    }

    /*!
     * @brief 缩放稠密矩阵。
     *
     * @details 按照原行列数创建行主序结果，复制输入数值后在设备端逐元素缩放。行列维度不参与重排。
     *
     * 输入为空形状时保持原行列数；结果在返回前调整为输入矩阵数值的内存策略。
     *
     * @tparam T 精度。
     *
     * @param[in] matrix 输入。
     *
     * @param[in] factor 系数。
     * @pre 元素数不超过 INT_MAX，外部访问已同步。
     *
     * @return 沿用输入策略的新矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::scale(matrix, 2.0);
     * @endcode
     */
    template <Scalar T>
    DenseMatrix<T> scale(const DenseMatrix<T>& matrix, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(matrix.values().size());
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
     * @brief 计算稠密矩阵 a+beta*b。
     *
     * @details 先核对行列数，按行主序将左矩阵复制到结果，再在对应槽位加上 beta 倍的右矩阵。输出与两个输入均可独立持有。
     *
     * 矩阵元素总数须适配数学库的整数长度。对于形状相同的空矩阵，直接返回沿用左策略的空结果。
     *
     * @throws std::invalid_argument 矩阵形状或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @param[in] beta 右系数。
     * @pre 形状和设备一致，元素数不超过 INT_MAX，外部访问已同步。
     * @return 沿用 a 策略的新矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::add(a, b);
     * @endcode
     */
    template <Scalar T>
    DenseMatrix<T> add(const DenseMatrix<T>& a, const DenseMatrix<T>& b, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (a.rowCount() != b.rowCount() || a.columnCount() != b.columnCount()) {
            throw std::invalid_argument("Dense matrix shapes must match");
        }
        const int count = detail::librarySize(a.values().size());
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
     * @brief 计算稠密矩阵差。
     *
     * @details 在相同形状和设备上以负一为右系数执行加法，得到逐项差值。保留左矩阵的行列数、行主序布局及内存策略。
     *
     * 当需要同时保留原矩阵和差分量时，可直接持有返回结果，两个输入供后续计算继续借用。
     *
     * @pre 形状和设备相容，元素总数不超过 INT_MAX，外部异步访问已经结束。
     * @throws std::invalid_argument 矩阵形状或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @return 沿用 a 策略的新矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::subtract(a, b);
     * @endcode
     */
    template <Scalar T>
    DenseMatrix<T> subtract(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/DenseMatrix", emberfield::NvtxColor::Cyan);
        return add(a, b, T{-1});
    }
    /*!
     * @brief 转置稠密矩阵。
     *
     * @details 交换行列维度，调用库将输入在位置 (i,j) 的值写到结果位置 (j,i)。输入和结果均采用各自形状的行主序布局。
     *
     * 任一维为零时只创建交换后的空形状。返回矩阵拥有独立存储并沿用输入内存策略。
     *
     * @tparam T 精度。
     * @param[in] matrix 输入。
     * @pre 行列数不超过 INT_MAX，外部访问已同步。
     * @return 沿用输入策略的行主序转置矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::transpose(matrix);
     * @endcode
     */
    template <Scalar T>
    DenseMatrix<T> transpose(const DenseMatrix<T>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::transpose/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int rows = detail::librarySize(matrix.rowCount()), columns = detail::librarySize(matrix.columnCount());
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
     * @brief 计算稠密矩阵向量积。
     *
     * @details 核对输入向量长度等于行主序矩阵列数。以矩阵的每一行和向量做内积，在设备上得到长度等于行数的结果。
     *
     * 列数为零时每个输出分量均为零。结果沿用矩阵数值的内存策略，可直接用于后续线性代数组合。
     *
     * @throws std::invalid_argument 乘积内维或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] matrix 左矩阵。
     * @param[in] vector 右向量。
     * @pre 内维度和设备一致，维度不超过 INT_MAX，外部访问已同步。
     * @return 沿用矩阵策略的新向量。
     * @code{.cpp}
     * auto result = emberfield::linalg::multiply(matrix, vector);
     * @endcode
     */
    template <Scalar T>
    Vector<T> multiply(const DenseMatrix<T>& matrix, const Vector<T>& vector) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (matrix.columnCount() != vector.size()) {
            throw std::invalid_argument("Matrix-vector inner dimensions must match");
        }
        const int rows = detail::librarySize(matrix.rowCount()), columns = detail::librarySize(matrix.columnCount());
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
     * @brief 计算稠密矩阵乘积。
     *
     * @details
     * 左矩阵的列与右矩阵的行形成收缩维。计算库使用行主序操作数生成左行数乘右列数的结果矩阵，并保持其值的行主序排列。
     *
     * 没有可累加项时生成对应形状的零矩阵。结果使用独立存储，并恢复到左矩阵数值的内存策略。
     *
     * @throws std::invalid_argument 乘积内维或设备不相容。
     *
     * @tparam T 精度。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @pre 内维度和设备一致，维度不超过 INT_MAX，外部访问已同步。
     * @return 沿用 a 策略的新矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::multiply(a, b);
     * @endcode
     */
    template <Scalar T>
    DenseMatrix<T> multiply(const DenseMatrix<T>& a, const DenseMatrix<T>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/DenseMatrix", emberfield::NvtxColor::Cyan);
        if (a.columnCount() != b.rowCount()) {
            throw std::invalid_argument("Matrix inner dimensions must match");
        }
        const int rows = detail::librarySize(a.rowCount()), columns = detail::librarySize(b.columnCount()),
                  inner = detail::librarySize(a.columnCount());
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
     * @brief 计算稠密矩阵 Frobenius 范数。
     *
     * @details 将矩阵的行主序元素视为一个连续向量，计算所有元素平方和的平方根。返回主机标量，与行列重新布局无关。
     *
     * 空矩阵返回零。调用方可用该值衡量矩阵整体大小或比较差分矩阵。
     *
     * @tparam T 精度。
     * @param[in] matrix 输入。
     * @pre 元素数不超过 INT_MAX，外部访问已同步。
     * @return 范数。
     * @code{.cpp}
     * auto value = emberfield::linalg::frobeniusNorm(matrix);
     * @endcode
     */
    template <Scalar T>
    T frobeniusNorm(const DenseMatrix<T>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::frobeniusNorm/DenseMatrix", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(matrix.values().size());
        if (!count) {
            return T{};
        }
        detail::OperationScope scope(matrix.values().deviceId());
        auto input = detail::deviceCopy(matrix.values());
        return detail::blasNorm(count, input.deviceData(), false);
    }

    /*!
     * @brief 缩放 CSR 数值，保持原稀疏结构（含重复项）不变。
     *
     * @details 复制原矩阵，保持行偏移、列顺序和重复条目。数值取设备副本后逐槽乘以系数，再经主机副本写入结果。
     *
     * 结果沿用源矩阵的内存策略和索引宽度。系数为零时显式条目仍保留，因而适用于后续依赖原结构的调用。
     *
     * @tparam T 精度。
     *
     * @tparam I 索引。
     * @param[in] matrix 输入。
     *
     * @param[in] factor 系数。
     *
     * @pre 非零数不超过 INT_MAX，外部访问已同步。
     * @return 沿用输入策略的新 CSR；数值缩放由 cuBLAS 完成。
     * @code{.cpp}
     * auto result = emberfield::linalg::scale(matrix, 2.0);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> scale(const CsrMatrix<T, I>& matrix, std::type_identity_t<T> factor) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::scale/CsrMatrix", emberfield::NvtxColor::Cyan);
        const int count = detail::librarySize(matrix.nonZeroCount());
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
     * @brief 计算 CSR 与向量乘积（SpMV）。
     *
     * @details 将左矩阵规范化为库乘法所需的
     * CSR，合并位置相同的重复条目，以每一稀疏行与输入向量求内积。输出长度为左矩阵的行数。
     *
     * 空模式得到全零结果。此重载按调用准备描述符和输入，固定矩阵的迭代求解应复用专用 SpMV 计划。
     *
     * @throws std::invalid_argument 乘积内维或设备不相容。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] matrix 左矩阵。
     * @param[in] vector 右向量。
     * @pre 内维度和设备一致，外部访问已同步。
     * @return 沿用矩阵策略的新向量，支持 32/64 位结构索引。
     * @code{.cpp}
     * auto result = emberfield::linalg::multiply(matrix, vector);
     * @endcode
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
     * @brief 计算 CSR 与稠密矩阵乘积（SpMM）。
     *
     * @details 用规范化的 CSR
     * 作为左操作数，对右侧行主序矩阵的各列执行同一稀疏变换。输出是左行数乘右列数的行主序稠密矩阵。
     *
     * 左模式为空或右矩阵无列时直接得到对应形状的零结果。输出的存储策略取自左矩阵。
     *
     * @throws std::invalid_argument 乘积内维或设备不相容。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] matrix 左 CSR。
     * @param[in] dense 右矩阵。
     * @pre 内维度和设备一致，外部访问已同步。
     * @return 沿用左策略的行主序矩阵。
     * @code{.cpp}
     * auto result = emberfield::linalg::multiply(sparse, dense);
     * @endcode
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
     * @brief 计算 CSR 的 a+beta*b。
     *
     * @details 将两个相同形状的输入转为使用 32 位库索引的规范 CSR，再按相同行列位置合并并对右操作数应用
     * beta。结果转换回模板索引类型和左操作数的存储策略。
     *
     * 两者均无显式条目时返回同形状的空模式。即使调用方使用 64 位索引类型，计算路径仍须满足库的 32 位限制。
     *
     * @throws std::invalid_argument 矩阵形状或设备不相容。
     * @throws std::length_error 行列数或输入条目数超过计算库整数限制。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @param[in] beta 右系数。
     * @pre 形状和设备一致，行列及非零数适配 int，外部访问已同步。
     * @return 沿用 a 策略和索引类型的规范化 CSR。
     * @code{.cpp}
     * auto result = emberfield::linalg::add(a, b);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> add(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b, std::type_identity_t<T> beta = T{1}) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::add/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (a.rowCount() != b.rowCount() || a.columnCount() != b.columnCount()) {
            throw std::invalid_argument("CSR shapes must match");
        }
        detail::librarySize(a.rowCount());
        detail::librarySize(a.columnCount());
        detail::librarySize(a.nonZeroCount());
        detail::librarySize(b.nonZeroCount());
        detail::OperationScope scope(detail::commonDevice({a.rowOffsets().deviceId(), b.rowOffsets().deviceId()}));
        if (!a.nonZeroCount() && !b.nonZeroCount()) {
            return detail::emptySparse<T, I>(a.rowCount(), a.columnCount(), a.values().memoryStrategy());
        }
        auto left = detail::canonical<int>(a), right = detail::canonical<int>(b);
        const auto output = detail::sparseAdd(left, right, beta);
        return detail::restoreSparse<T, I>(a.rowCount(), a.columnCount(), output, a.values().memoryStrategy());
    }
    /*!
     * @brief 计算 CSR 矩阵差。
     *
     * @details 以负一为右系数复用稀疏加法。两边先按行和列合并重复位置，输出为独立的规范 CSR，索引类型与左矩阵相同。
     *
     * 适用于对比同一稀疏算子的两次构造结果。与加法一样，内部计算对行列数和条目数采用 32 位限制。
     *
     * @pre 形状和设备相容，行列和条目数可用 int 表示，外部异步访问已经结束。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @return 规范化 CSR。
     * @code{.cpp}
     * auto result = emberfield::linalg::subtract(a, b);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> subtract(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::subtract/CsrMatrix", emberfield::NvtxColor::Cyan);
        return add(a, b, T{-1});
    }
    /*!
     * @brief 用 cuSPARSE 转置 CSR。
     *
     * @details 先规范化并合并重复位置，再交换每个有效条目的行列角色，由库生成新行偏移与列索引。结果恢复为模板索引类型。
     *
     * 空结构返回交换行列维度的空结构。所有结果沿用输入策略，库路径的行列及条目数仍须满足 32 位整数范围。
     *
     * @throws std::length_error 行列数或条目数超过计算库整数限制。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] matrix 输入。
     * @pre 行列和非零数适配 int，外部访问已同步。
     * @return 沿用输入策略和索引类型的规范化转置 CSR。
     * @code{.cpp}
     * auto result = emberfield::linalg::transpose(matrix);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> transpose(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::transpose/CsrMatrix", emberfield::NvtxColor::Cyan);
        detail::librarySize(matrix.rowCount());
        detail::librarySize(matrix.columnCount());
        detail::librarySize(matrix.nonZeroCount());
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        if (!matrix.nonZeroCount()) {
            return detail::emptySparse<T, I>(matrix.columnCount(), matrix.rowCount(), matrix.values().memoryStrategy());
        }
        auto input = detail::canonical<int>(matrix);
        return detail::restoreSparse<T, I>(matrix.columnCount(), matrix.rowCount(), detail::sparseTranspose(input),
                                           matrix.values().memoryStrategy());
    }
    /*!
     * @brief 计算 CSR 矩阵乘积（SpGEMM）。
     *
     * @details
     * 检查收缩维后把两侧规范化，再执行稀疏矩阵矩阵乘法。库负责确定积的结构并计算对应数值，之后结果转换回模板索引类型。
     *
     * 任一输入无显式条目时返回正确形状的空模式。由于乘积的填充率可能高于输入，调用者在估算工作区和结果容量时应计入新增条目。
     *
     * @throws std::invalid_argument 乘积内维或设备不相容。
     * @throws std::length_error 行列数或输入条目数超过计算库整数限制。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] a 左矩阵。
     * @param[in] b 右矩阵。
     * @pre 内维度和设备一致，行列、输入及输出非零数适配 int，外部访问已同步。
     * @return 沿用 a 策略和索引类型的规范化 CSR。
     * @code{.cpp}
     * auto result = emberfield::linalg::multiply(a, b);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    CsrMatrix<T, I> multiply(const CsrMatrix<T, I>& a, const CsrMatrix<T, I>& b) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::multiply/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (a.columnCount() != b.rowCount()) {
            throw std::invalid_argument("Sparse matrix inner dimensions must match");
        }
        detail::librarySize(a.rowCount());
        detail::librarySize(a.columnCount());
        detail::librarySize(b.columnCount());
        detail::librarySize(a.nonZeroCount());
        detail::librarySize(b.nonZeroCount());
        detail::OperationScope scope(detail::commonDevice({a.rowOffsets().deviceId(), b.rowOffsets().deviceId()}));
        if (!a.nonZeroCount() || !b.nonZeroCount()) {
            return detail::emptySparse<T, I>(a.rowCount(), b.columnCount(), a.values().memoryStrategy());
        }
        auto left = detail::canonical<int>(a), right = detail::canonical<int>(b);
        return detail::restoreSparse<T, I>(a.rowCount(), b.columnCount(), detail::sparseGemm(left, right),
                                           a.values().memoryStrategy());
    }
    /*!
     * @brief 计算 CSR 的 Frobenius 范数，先合并重复项。
     *
     * @details
     * 先合并相同矩阵坐标的重复条目，再对规范数值求二范数。这样度量的是矩阵本身，两个重复条目的贡献先在坐标内求和，再参与平方归约。
     *
     * 未存储的位置视为零。输入没有显式条目时返回零，返回值为可直接读取的主机标量。
     *
     * @tparam T 精度。
     * @tparam I 索引。
     * @param[in] matrix 输入。
     * @pre 规范化后非零数不超过 INT_MAX，外部访问已同步。
     * @return 矩阵范数。
     * @code{.cpp}
     * auto value = emberfield::linalg::frobeniusNorm(matrix);
     * @endcode
     */
    template <Scalar T, CsrIndex I>
    T frobeniusNorm(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::frobeniusNorm/CsrMatrix", emberfield::NvtxColor::Cyan);
        if (!matrix.nonZeroCount()) {
            return T{};
        }
        detail::OperationScope scope(matrix.rowOffsets().deviceId());
        auto input = detail::canonical<I>(matrix);
        return detail::blasNorm(detail::librarySize(input.nonZeroCount()), input.deviceValues(), false);
    }
} // namespace emberfield::linalg
