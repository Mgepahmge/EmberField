/**
 * @file include/Backend/Solver/LinearAlgebra/Backend.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 声明 cuBLAS、cuSPARSE 后端和运算设备守卫，供上层模板复用。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#pragma once
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <vector>

namespace emberfield::linalg {

    /**
     * @brief 提供线性代数内部设备管理、库调用与结果传输设施。
     */
    namespace detail {
        /*!
         * @brief 在GPU检查行内严格列序，不缓存来源指针或数值状态。
         * @tparam I 有符号CSR索引。
         * @param[in] rows 行数。
         * @param[in] offsets 合法CSR偏移。
         * @param[in] columns 合法列数组。
         * @pre 当前设备正确，输入已完成且可设备访问。
         * @return 有序唯一为true，重复或无序为false；空矩阵为true。
         * @code
         * auto sorted = canonicalPattern(n, rp, ci);
         * @endcode
         */
        template <CsrIndex I>
        bool canonicalPattern(std::size_t rows, const I* offsets, const I* columns);
        /*!
         * @brief 在GPU检查浮点数组有限性，只下载一个状态。
         * @tparam T Scalar精度。
         * @param[in] count 元素数。
         * @param[in] values 设备数组。
         * @pre 当前设备正确且数组已完成。
         * @return 全部有限为true；空数组为true。
         * @code
         * auto finite = finiteValues(n, values);
         * @endcode
         */
        template <Scalar T>
        bool finiteValues(std::size_t count, const T* values);


        /**
         * @struct emberfield::linalg::detail::SparseHostData
         * @brief 保存 cuSPARSE 生成的主机端 CSR 结果，结构索引使用 int。
         * @tparam T 浮点精度。
         * @code
         * SparseHostData<double> result;
         * @endcode
         */
        template <Scalar T>
        struct SparseHostData {
            std::vector<int> offsets_; //!< 按行排列的偏移。
            std::vector<int> columns_; //!< 非零元素列索引。
            std::vector<T> values_; //!< 非零元素数值。
        };

        /*!
         * @brief 缩放设备数据。

         * @param[in] count 元素数。

         * @param[in] alpha 系数。

         * @param[in] values 设备数据。
         * @pre count 非负，地址有效，当前设备正确。

         * @note 无返回值。
         * @code
         * blasScale(3, 2.0, pointer);
         * @endcode
         */
        template <Scalar T>
        void blasScale(int count, T alpha, T* values);
        /*!
         * @brief 累加 alpha*x 到 y。
         * @param[in] count 元素数。
         * @param[in] alpha 系数。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 地址有效且所属当前设备。
         * @note 无返回值。
         * @code
         * blasAxpy(3, 2.0, x, y);
         * @endcode
         */
        template <Scalar T>
        void blasAxpy(int count, T alpha, const T* x, T* y);
        /*!
         * @brief 计算点积。
         * @param[in] count 元素数。
         * @param[in] x 输入。
         * @param[in] y 输入。
         * @pre 地址有效且所属当前设备。
         * @return 点积。
         * @code
         * auto value = blasDot(3, x, y);
         * @endcode
         */
        template <Scalar T>
        T blasDot(int count, const T* x, const T* y);
        /*!
         * @brief 计算范数。
         * @param[in] count 元素数。
         * @param[in] x 输入。
         * @param[in] oneNorm 是否计算一范数。
         * @pre 地址有效且所属当前设备。
         * @return 范数。
         * @code
         * auto value = blasNorm(3, x, false);
         * @endcode
         */
        template <Scalar T>
        T blasNorm(int count, const T* x, bool oneNorm);
        /*!
         * @brief 转置行主序矩阵。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] input 输入。
         * @param[out] output 输出。
         * @pre 维度正且地址有效，输入输出不重叠。
         * @note 无返回值。
         * @code
         * blasTranspose(2, 3, a, b);
         * @endcode
         */
        template <Scalar T>
        void blasTranspose(int rows, int columns, const T* input, T* output);
        /*!
         * @brief 计算行主序矩阵向量积。
         * @param[in] rows 行数。
         * @param[in] columns 列数。
         * @param[in] matrix 矩阵。
         * @param[in] x 向量。
         * @param[out] y 输出。
         * @pre 维度正且地址有效。
         * @note 无返回值。
         * @code
         * blasGemv(2, 3, a, x, y);
         * @endcode
         */
        template <Scalar T>
        void blasGemv(int rows, int columns, const T* matrix, const T* x, T* y);
        /*!
         * @brief 计算行主序矩阵乘积。
         * @param[out] rows 结果行数。
         * @param[out] columns 结果列数。
         * @param[in] inner 内维度。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @param[out] c 输出。
         * @pre 维度正且地址有效。
         * @note 无返回值。
         * @code
         * blasGemm(2, 4, 3, a, b, c);
         * @endcode
         */
        template <Scalar T>
        void blasGemm(int rows, int columns, int inner, const T* a, const T* b, T* c);
        /*!
         * @brief 用 cuSPARSE 计算 CSR 向量积。
         * @param[in] matrix 已规范化的设备 CSR。
         * @param[in] x 输入。
         * @param[out] y 输出。
         * @pre 非零矩阵及指针属于当前设备。
         * @note 无返回值。
         * @code
         * sparseMv(matrix, x, y);
         * @endcode
         */
        template <Scalar T, CsrIndex I>
        void sparseMv(const CsrMatrix<T, I>& matrix, const T* x, T* y);
        /*!
         * @brief 用 cuSPARSE 计算 CSR 与行主序矩阵乘积。
         * @param[in] matrix 已规范化 CSR。
         * @param[in] columns 右矩阵列数。
         * @param[in] b 右矩阵。
         * @param[out] c 输出。
         * @pre 非零矩阵及指针属于当前设备。
         * @note 无返回值。
         * @code
         * sparseMm(matrix, 3, b, c);
         * @endcode
         */
        template <Scalar T, CsrIndex I>
        void sparseMm(const CsrMatrix<T, I>& matrix, std::size_t columns, const T* b, T* c);
        /*!
         * @brief 用 cuSPARSE 合并两个 CSR。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @param[in] beta 右矩阵系数。
         * @pre 形状相同，结构有序且无重复，索引为 int。
         * @return 主机结果。
         * @code
         * auto result = sparseAdd(a, b, 1.0);
         * @endcode
         */
        template <Scalar T>
        SparseHostData<T> sparseAdd(const CsrMatrix<T, int>& a, const CsrMatrix<T, int>& b, T beta);
        /*!
         * @brief 用 cuSPARSE 转置 CSR。
         * @param[in] matrix 规范化 int 索引矩阵。
         * @pre 非零且属于当前设备。
         * @return 主机结果。
         * @code
         * auto result = sparseTranspose(matrix);
         * @endcode
         */
        template <Scalar T>
        SparseHostData<T> sparseTranspose(const CsrMatrix<T, int>& matrix);
        /*!
         * @brief 用 cuSPARSE 计算稀疏乘积。
         * @param[in] a 左矩阵。
         * @param[in] b 右矩阵。
         * @pre 内维度匹配，规范化的非零 int 索引矩阵属于当前设备。
         * @return 主机结果。
         * @code
         * auto result = sparseGemm(a, b);
         * @endcode
         */
        template <Scalar T>
        SparseHostData<T> sparseGemm(const CsrMatrix<T, int>& a, const CsrMatrix<T, int>& b);
    } // namespace detail
} // namespace emberfield::linalg
