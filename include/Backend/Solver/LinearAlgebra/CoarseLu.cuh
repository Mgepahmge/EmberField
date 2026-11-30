/**
 * @file include/Backend/Solver/LinearAlgebra/CoarseLu.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供带部分主元选择的小规模主机 LU 计划。
 *
 * @details 构造函数下载 CSR 系数并调用 Core 生成行主序 LU 因子与行交换表。apply
 * 下载右端项到可重用工作区，按主元交换、前代和回代求解并上传结果。
 *
 * 适合由调用方限制阶数的小系统。资源随计划释放，因子可用于同一系数矩阵的多个右端项。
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
     * @brief 使用部分主元 LU 求解有界的小规模粗层系统；不依赖 cuSOLVER。
     * @details 构造时将 CSR 累加为行主序稠密矩阵，记录逐步主元交换并原地保存 LU。
     * apply 仅应用交换、前代和回代，复用主机右端缓存；不会重新分解矩阵。
     * 时间开销为构造 O(n^3)、每次求解 O(n^2)，空间 O(n^2)。本类不自行限定 n，
     * 因而调用者必须在构造之前限制规模。AMG 使用独立的 GPU 粗层接口，不调用本类。
     * @par 数值与所有权
     * 不引用来源矩阵，因子由对象独占。主元相对全局最大元素过小或因子非有限时拒绝分解。
     * 该检查不是条件数估计；病态系统可能需要更高精度或不同粗层策略。
     * @par 数据传输
     * apply 下载 rhs 到主机缓存并上传解，支持输入输出别名、保留输出策略与地址。
     * 同一实例的主机缓存可变，不支持并发 apply；不承担外层收敛判断。
     * @code{.cpp}
     * CoarseLu<double> coarse(matrix);
     * coarse.apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T>
    class CoarseLu {
    public:
        /*!
         * @brief 下载并分解粗矩阵。
         *
         * @details 从 CSR
         * 获取主机副本，在稠密行主序工作区累加各坐标的系数。采用部分主元选择分解方阵，并记录每一步主元位置。
         *
         * 原矩阵完成导入后可释放。计划保留因子及一个右端缓存，后续调用只做三角求解。由于工作区和分解成本随方阵阶数快速增长，调用者应先落实粗层规模预算。
         *
         * @throws std::invalid_argument 输入不是非空方阵。
         *
         * @tparam I 索引。
         * @param[in] matrix 粗矩阵。
         * @pre 方阵，调用者已限制维度。
         * @note 无返回值。
         * @code{.cpp}
         * CoarseLu<double> lu(a);
         * @endcode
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
         * @brief 用主机端粗矩阵因子求解一个右端。
         *
         * @details
         * 确认向量的长度和设备，随后将 RHS 下载到复用缓存。Core 使用已构建的 LU
         * 和主元表，依次进行行交换、前代和回代；完成后将解重新上传到目标。
         *
         * 因子只读，新的右端无需重复分解。输入输出可别名，因为在写回前已取得完整输入副本；调用者须避免在同一个对象上并发求解。
         * @param[in] rhs 右端项。
         * @param[out] x 输出。
         * @pre 长度等于粗层维度且设备一致。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * coarse.apply(b, x);
         * @endcode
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
