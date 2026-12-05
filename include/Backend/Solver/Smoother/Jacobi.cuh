/**
 * @file include/Backend/Solver/Smoother/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供固定扫描次数的带权 Jacobi 平滑器。
 *
 * @details 组件准备与矩阵绑定的逆对角、稀疏乘法计划和工作区。Core 借用资源计算各轮的带权残差校正。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/Diagonal.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Smoother/Smoother.cuh>
#include <Core/Algorithms/Solver/Jacobi.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <cmath>

namespace emberfield {
    /**
     * @struct emberfield::JacobiSmrOptions
     * @brief 控制单次 Jacobi 平滑调用内部的扫描次数和权重。
     *
     * @details 每轮以此权重缩放逆对角乘残差所得的校正。外层可重复调用同一个已准备组件。
     * @tparam T 权重的实数精度。
     */
    template <linalg::Scalar T>
    struct JacobiSmrOptions {
        int sweeps_{2}; //!< 单次调用的扫描次数，默认 2，至少为 1。
        T weight_{T(2) / T(3)}; //!< 有限权重，取 (0, 2)，默认为 2/3。
    };

    /**
     * @class emberfield::Jacobi
     * @brief 用固定次数的带权 Jacobi 扫描更新已有近似解。
     *
     * @details 对每一轮，先用旧近似解计算完整矩阵乘积，再逐项以逆对角缩放残差并累加带权校正。
     * 所有项使用同一次矩阵乘积，扫描次数由 JacobiSmrOptions 固定。
     *
     * @par 矩阵条件与资源
     * setup() 要求非空有限 CSR 方阵。矩阵规范化后，每行对角须非零且倒数有限。
     * 准备成功后实例独占乘法计划、规范快照和工作向量，原矩阵可释放。系数或结构改变后重新准备。
     * 准备异常保留上一成功状态。同一实例上的操作串行执行。
     *
     * @par 初值与写回
     * apply() 暂存 rhs 与已初始化的 x，支持双方引用同一向量。内部迭代成功后复制结果到 x 的原有分配。
     * 再次调用时可沿用 x 作为新初值。工作区在运算异常后可能留有部分结果。
     *
     * @tparam T 系数及向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 调用方已提供有效矩阵、同设备的右端及初始化过的近似解。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     *
     * void smoothTwiceWithJacobi(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     const emberfield::JacobiSmrOptions<double> options{2, 0.75};
     *     emberfield::Jacobi<double> smoother(options);
     *     smoother.setup(matrix);
     *     smoother.apply(rhs, x);
     *     smoother.apply(rhs, x);
     *     // 共执行四次扫描，第二次调用沿用第一次结果。
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Jacobi final : public Smoother<T, I> {
    public:
        /*!
         * @brief 保存并校验固定平滑参数。
         * @param[in] options 扫描次数和松弛权重。
         * @throws std::invalid_argument 扫描次数小于 1，或权重非有限或超出开区间 (0, 2)。
         */
        explicit Jacobi(JacobiSmrOptions<T> options = {}) : options_(options) {
            if (options.sweeps_ < 1 || !std::isfinite(options.weight_) || options.weight_ <= 0 ||
                options.weight_ >= 2) {
                throw std::invalid_argument("Invalid Jacobi parameters");
            }
        }
        /**
         * @brief 用扫描次数和权重构造带权 Jacobi 平滑器。
         * @param[in] sweeps 单次调用内部的扫描次数，至少为 1。
         * @param[in] weight 有限松弛权重，取 (0, 2)，默认 2/3。
         * @throws std::invalid_argument 扫描次数或权重不满足要求。
         */
        explicit Jacobi(int sweeps, T weight = T(2) / T(3)) : Jacobi(JacobiSmrOptions<T>{sweeps, weight}) {}
        /*!
         * @brief 为给定 CSR 方阵建立平滑状态。
         *
         * @details
         * 在矩阵设备创建候选规范快照、乘法计划和向量缓冲区。提取该快照的逆对角后才提交候选。若提取或分配失败，保留旧状态。
         *
         * @param[in] matrix 用于准备的 CSR 方阵。
         * @pre 调用方已经完成矩阵的外部写入，同一实例正处于空闲状态。
         * @throws std::invalid_argument 矩阵形状、系数或规范化后的对角不合要求。
         * @throws std::length_error 矩阵尺寸超出运算计划支持范围。
         * @throws CudaError 设备切换、传输或设备运算失败。
         * @note 分配及数学库错误向调用方传播。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Jacobi::setup", emberfield::NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto next = std::make_unique<State>(matrix);
            next->inverse_ = linalg::inverseDiagonal(next->context_.matrix());
            state_ = std::move(next);
        }
        /*!
         * @brief 从给定近似解执行平滑并写回更新结果。
         *
         * @details 先保存 rhs 和 x，再调用 Core
         * 逐轮更新。两项输入先于输出写回被复制，因此支持别名。扫描期间的运算异常会在最终复制前传播，后续调用重新载入输入。
         *
         * @param[in] rhs 右端项。
         * @param[in,out] x 进入时保存已初始化的近似解，返回时保存更新后的解。
         * @pre 已成功 setup。向量长度和设备与准备矩阵一致，冲突的外部异步访问已完成。对同一实例串行调用。
         * @throws std::logic_error 尚未完成准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @note 复制及计算失败的异常向调用方传播。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Jacobi::apply", emberfield::NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Jacobi requires setup");
            }
            auto& s = *state_;
            const auto& matrix = s.context_.matrix();
            iteration::validateVectors(matrix.rowCount(), matrix.rowOffsets().deviceId(), rhs, x);
            s.rhs_.copyDataFrom(rhs);
            s.x_.copyDataFrom(x);
            auto operations = s.context_.operations();
            algorithms::jacobi(options_.sweeps_, options_.weight_, operations, s.inverse_, s.rhs_, s.x_, s.product_);
            x.copyDataFrom(s.x_);
        }

    private:
        /**
         * @struct emberfield::Jacobi::State
         * @brief 独占规范矩阵运算上下文、逆对角及可复用的扫描工作向量。
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 矩阵快照与持久化库资源。
            Vector<T> inverse_, //!< 逆对角线。
                rhs_, //!< 内部右端项副本。
                x_, //!< 当前近似解。
                product_; //!< 当前近似解的矩阵乘积。
            /*!
             * @brief 在当前设备准备矩阵计划和扫描所需向量。
             * @param[in] matrix 本次准备的系数矩阵。
             * @pre 当前设备与矩阵所属设备一致。
             * @note 逆对角的有效值由 setup 随后填入。
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), inverse_(matrix.rowCount()), rhs_(matrix.rowCount()), x_(matrix.rowCount()),
                product_(matrix.rowCount()) {}
        };
        JacobiSmrOptions<T> options_; //!< 固定扫描和权重。
        std::unique_ptr<State> state_; //!< setup 成功后建立的独占状态。
    };
} // namespace emberfield
