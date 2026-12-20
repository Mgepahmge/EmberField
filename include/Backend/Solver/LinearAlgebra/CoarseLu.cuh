/**
 * @file include/Backend/Solver/LinearAlgebra/CoarseLu.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供复用主机部分主元 LU 因子的粗层求解入口。
 *
 * @details Backend 负责主机矩阵和右端暂存，以及主机和设备之间的数据传输。Core 负责分解及三角求解。
 */
#pragma once
#include <Core/Algorithms/Solver/CoarseLu.cuh>
#include <Core/DataStructure/Execution/BufferTransfers.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>

namespace emberfield::linalg {
    /**
     * @class emberfield::linalg::CoarseLu
     * @brief 为小规模非空 CSR 方阵建立可重复使用的主机 LU 计划。
     *
     * @details 构造借用 CSR，复制行偏移、列号与系数到主机，建立紧凑行主序 LU 及逐步行交换表。
     * 分解检查主元能否按其数值尺度使用。构造成功后因子独立于来源矩阵，适合粗层多次求解。
     * 计划开销随矩阵阶数的平方增长，外层流程负责选择适宜的粗层规模。
     *
     * @par 应用与状态
     * apply() 暂存右端，先按主元表重排，再执行前代与回代，最后复制到预分配的结果向量。
     * 可将同一个向量作为输入与输出。计划持有可写右端缓存，同一实例须串行调用。
     * 系数改变时重新构造计划。调用方按外层要求验证最终解的有限性或残差。
     *
     * @tparam T 分解与求解的实数精度。
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Solver/LinearAlgebra/CoarseLu.cuh>
     *
     * void solveTwoCoarseSystems(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& first, const emberfield::Vector<double>& second,
     *     emberfield::Vector<double>& x, emberfield::Vector<double>& y) {
     *     emberfield::linalg::CoarseLu<double> plan(matrix);
     *     plan.apply(first, x);
     *     plan.apply(second, y);
     * }
     * @endcode
     */
    template <linalg::Scalar T>
    class CoarseLu {
    public:
        /*!
         * @brief 将粗层 CSR 复制到主机并生成部分主元 LU。
         * @details 分配阶数平方的因子数组以及等阶的主元和右端缓存。分解异常时，候选成员由析构清理。
         * @tparam I 来源 CSR 的索引类型。
         * @param[in] matrix 有限系数的非空 CSR 方阵。
         * @pre 外部矩阵写入已完成，CSR 满足 Core 分解的结构契约。
         * @throws std::invalid_argument 矩阵形状、主元或因子未通过检查。
         * @throws std::length_error 所需因子规模超出可表示或可分配范围。
         * @note 设备复制和主机分配异常直接传播。
         */
        template <CsrIndex I>
        explicit CoarseLu(const CsrMatrix<T, I>& matrix) :
            n_(matrix.rowCount()), lu_(emberfield::detail::checkedProduct(n_, n_), 0), pivots_(n_), rhs_(n_) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::CoarseLu::CoarseLu", emberfield::NvtxColor::Cyan);
            if (!n_ || n_ != matrix.columnCount()) {
                throw std::invalid_argument("Coarse LU requires a nonempty square matrix");
            }
            const auto offsets = linalg::detail::hostCopy(matrix.rowOffsets());
            const auto columns = linalg::detail::hostCopy(matrix.columnIndices());
            const auto values = linalg::detail::hostCopy(matrix.values());
            algorithms::solver::factorCoarseLu<T, I>(n_, offsets, columns, values, lu_, pivots_);
        }

        /*!
         * @brief 用保存的因子求解一组右端。
         * @details 同步复制输入到主机缓存，执行三角求解并覆盖输出。允许输入输出引用同一向量。
         * @param[in] rhs 待求解右端。
         * @param[out] x 已分配的输出向量，长度等于矩阵阶数。
         * @pre 两个向量设备兼容，外部冲突访问已完成。实例串行使用。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @note 复制异常向上层传播。进入最终复制前的失败只影响内部缓存。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::CoarseLu::apply", emberfield::NvtxColor::Cyan);
            if (rhs.size() != n_ || x.size() != n_) {
                throw std::invalid_argument("Coarse LU vector shape mismatch");
            }
            detail::commonDevice({rhs.deviceId(), x.deviceId()});
            rhs.copyToHost(rhs_);
            algorithms::solver::solveCoarseLu<T>(n_, lu_, pivots_, rhs_);
            x.copyFromHost(rhs_);
        }

    private:
        std::size_t n_; //!< 粗层维度。
        std::vector<T> lu_; //!< 行主序 LU 因子。
        std::vector<std::size_t> pivots_; //!< 每一步的行交换。
        std::vector<T> rhs_; //!< 三角求解缓存。
    };

} // namespace emberfield::linalg
