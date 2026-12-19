/**
 * @file include/Backend/Solver/Smoother/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供对角预条件的固定阶 Chebyshev 平滑。
 *
 * @details Backend 管理设备矩阵、SpMV 计划与工作区，Core 负责三项递推和逐点更新。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Smoother/Options.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/Chebyshev.cuh>
#include <Core/Algorithms/Solver/LocalBlock.cuh>

namespace emberfield {
    /**
     * @class emberfield::ChebyshevSmoother
     * @brief 以固定次数的对角缩放 Chebyshev 半迭代更新已有近似解。
     *
     * @details 每轮从当前解计算 Ax，以逆对角缩放残差 b − Ax，再将本轮残差与上一方向组合成新的校正方向。
     * 矩阵乘积由已准备的 SpMV 计划计算，残差缩放、方向更新和解累加在一次设备遍历中完成。
     * 每次 apply() 从传入的 x 出发，系数和方向从第一轮重新开始，固定执行 sweeps_ 次更新。
     * 轮内无需计算残差范数，返回前检查整个近似解的有限性。
     *
     * @par 矩阵条件与谱区间
     * 矩阵须为非空、有限的 CSR 方阵，规范化后各行对角须为正且倒数有限。设 D 为 A 的对角部分，
     * 区间对应 D⁻¹A。对称正定性和区间的适用性由调用方保证。用作多重网格平滑时可选择需要衰减的高端谱段，
     * 各层应按本层矩阵选择区间。上界低估时，区间之外的误差分量可能放大。
     *
     * @par 准备、应用与复用
     * setup() 在矩阵设备上建立独立的规范快照、SpMV 计划和五个等阶向量，分别存放逆对角、右端、近似解、
     * 矩阵乘积和校正方向。逆对角在设备上提取，成功后可释放原矩阵。矩阵改变时须重新准备并核对区间。
     * apply() 在写回前暂存 rhs 和 x，允许两者引用同一向量。连续调用可沿用上次结果，仍按独立的固定阶多项式执行。
     *
     * @par 失败边界
     * 候选准备失败保留上次成功状态。应用过程中发生异常时内部缓存可能已更新。
     * 末态通过有限性检查后才开始写回，下一次调用重新载入输入。同一实例上的操作须串行。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型，默认 int。
     * @see emberfield::ChebyshevSmrOptions
     * @see emberfield::algorithms::chebyshevSmooth
     *
     * @par 使用示例
     * 调用方给出当前矩阵的目标谱段，rhs 和已初始化的 x 位于矩阵设备。本例在同一份计划上执行两次三轮平滑。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/Chebyshev.cuh>
     *
     * void smoothWithChebyshev(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, double lower, double upper) {
     *     const emberfield::ChebyshevSmrOptions<double> options{lower, upper, 3};
     *     emberfield::ChebyshevSmoother<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     smoother.apply(rhs, x);
     *     // 第二次以第一次写回的 x 为初值，重新执行三轮多项式递推。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class ChebyshevSmoother final : public Smoother<T, I> {
    public:
        /*!
         * @brief 校验并保存固定轮数和谱区间。
         *
         * @details 构造检查谱端点、递推系数的表示范围及正轮数。矩阵快照、逆对角和工作区由 setup() 建立。
         *
         * @param[in] options D⁻¹A 的目标谱段与单次应用的固定轮数。
         * @throws std::invalid_argument 轮数不足一轮或谱区间不合法。
         */
        explicit ChebyshevSmoother(ChebyshevSmrOptions<T> options) : options_(options) {
            algorithms::validateChebyshevInterval(options.lowerEigenvalue_, options.upperEigenvalue_);
            if (options.sweeps_ < 1) {
                throw std::invalid_argument("Chebyshev requires a positive sweep count");
            }
        }

        /*!
         * @brief 在矩阵设备准备 SpMV、逆对角和固定的迭代向量。
         *
         * @details 先校验形状，在矩阵设备创建候选上下文和等阶向量，再从规范矩阵提取正对角倒数。
         * 对角检查通过后才替换旧状态。候选失败时自动释放已分配资源，原先成功准备的状态仍可使用。
         *
         * @param[in] matrix 借用至函数返回的 CSR 系数矩阵。
         * @pre 矩阵外部写入已完成，实例无并发操作。
         * @throws std::invalid_argument 矩阵形状、系数或规范对角不符合要求。
         * @throws std::length_error 矩阵规模超出运算计划支持范围。
         * @throws CudaError 设备切换、内存分配或设备运算失败。
         * @note 主机分配和底层数学库异常向上传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::ChebyshevSmoother::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            const auto& a = next->context_.matrix();
            CudaBuffer<int> status(1);
            algorithms::local::positiveDiagonal(a.rowCount(), a.rowOffsets().deviceData(),
                                                a.columnIndices().deviceData(), a.deviceValues(), sizeof(I) == 8,
                                                next->inverse_.deviceData(), status.deviceData());
            state_ = std::move(next);
        }

        /*!
         * @brief 暂存输入并执行固定轮数的半迭代。
         *
         * @details 先验证尺寸及设备，在准备设备暂存 rhs 和 x，再将独立向量借给 Core 逐轮更新。
         * x 的原有分配在完成末态有限性检查后才写入。rhs 与 x 引用同一向量时，两份输入均取调用时的值。
         *
         * @param[in] rhs 输入右端。
         * @param[in,out] x 初始近似解及写回后的结果。
         * @pre 已成功 setup，向量与矩阵同阶同设备且冲突的外部访问已结束。
         * @throws std::logic_error 实例未准备。
         * @throws std::invalid_argument 向量形状或设备不匹配。
         * @throws std::runtime_error 最终结果含非有限分量。
         * @throws CudaError 设备切换、计算或复制失败。
         * @note 读入及运算异常可能修改内部缓存，下一次应用重新暂存输入。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::ChebyshevSmoother::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Chebyshev smoother requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.x_.size(), s.x_.deviceId(), rhs, x);
            linalg::detail::OperationScope scope(s.x_.deviceId());
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto ops = s.context_.operations();
            algorithms::chebyshevSmooth(options_.sweeps_, options_.lowerEigenvalue_, options_.upperEigenvalue_, ops,
                                        s.inverse_, s.rhs_, s.x_, s.product_, s.direction_);
            if (!linalg::detail::finiteValues(s.x_.size(), s.x_.deviceData())) {
                throw std::runtime_error("Nonfinite Chebyshev smoother result");
            }
            x.copyDataFrom(s.x_);
        }

    private:
        /**
         * @struct emberfield::ChebyshevSmoother::State
         * @brief 持有对角缩放平滑所需的矩阵计划和工作向量。
         *
         * @details 上下文和所有向量属于同一设备。每个向量等长于矩阵阶数，
         * inverse_ 在准备成功前填充，其余向量在 apply() 中暂存或覆盖。
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 规范 CSR 及运算计划。
            Vector<T> inverse_, //!< 规范矩阵的正对角倒数。
                rhs_, //!< 本次应用的右端副本。
                x_, //!< 本次应用的近似解。
                product_, //!< 更新前的矩阵向量乘积。
                direction_; //!< 多项式递推的校正方向。
            /*!
             * @brief 在矩阵设备构造上下文及五个独立向量。
             * @param[in] a 本次准备所依据的系数矩阵。
             * @pre 当前设备与 a 的所属设备一致。
             * @note 逆对角由 setup() 随后提取。分配或上下文创建失败时，候选资源自动释放。
             */
            explicit State(const CsrMatrix<T, I>& a) :
                context_(a), inverse_(a.rowCount()), rhs_(a.rowCount()), x_(a.rowCount()), product_(a.rowCount()),
                direction_(a.rowCount()) {}
        };
        ChebyshevSmrOptions<T> options_; //!< 固定配置。
        std::unique_ptr<State> state_; //!< 最近成功准备的状态。
    };
} // namespace emberfield
