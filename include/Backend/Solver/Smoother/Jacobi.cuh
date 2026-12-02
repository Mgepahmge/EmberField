/**
 * @file include/Backend/Solver/Smoother/Jacobi.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供带权 Jacobi 固定扫描平滑器。
 *
 * @details setup 准备矩阵上下文及逆对角；apply 以传入的初始解为起点，借用乘积工作区执行固定次数的带权扫描。
 *
 * 平滑器返回更新后的近似解，外层多重网格或其他调用者负责选择扫描次数和判断收敛。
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
     * @brief 指定每次 Jacobi 平滑的扫描次数和校正权重。
     */
    template <linalg::Scalar T>
    struct JacobiSmrOptions {
        int sweeps_{2}; //!< 正扫描次数。
        T weight_{T(2) / T(3)}; //!< 开区间 (0, 2) 内的权重。
    };

    /**
     * @class emberfield::Jacobi
     * @brief 复用逆对角线和向量缓存执行加权 Jacobi；实例不可并发调用。
     * @details setup 保存矩阵快照；失败后保留原状态。输入输出允许别名，支持所有内存策略。
     * @par 算法与职责
     * 每次扫描计算 product=A*x，然后执行 x+=weight*D^-1*(rhs-product)。
     * 矩阵向量积和逐项更新由独立线性代数接口实现，平滑器仅组合扫描流程。
     * 默认两次扫描、权重 2/3；它降低误差中的高频分量，不提供收敛判据。
     * 对一般矩阵，合法的权重区间不等于收敛保证。
     * @par 状态与所有权
     * State 独占矩阵上下文、逆对角线和四个长度相关缓存。
     * setup 先建立完整的新状态再替换旧状态，来源矩阵可随后修改或销毁。
     * apply 先暂存 rhs 和初值，再迭代并将结果复制回 x，因此允许 rhs 与 x 相同。
     * @par 同步与失败
     * apply 同步返回，保留 x 的地址和策略；工作区使用矩阵设备上的 global 存储。
     * 缺失或无效对角线在 setup 抛异常。执行期间 CUDA 错误向上传播；实例不可并发使用。
     * @code{.cpp}
     * Jacobi<double> smoother(2, 2.0 / 3);
     * smoother.setup(a);
     * smoother.apply(b, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Jacobi final : public Smoother<T, I> {
    public:
        /*!
         * @brief 指定平滑参数。
         * @param[in] options 扫描次数。
         * @pre sweeps 正，weight 有限且在 (0,2) 内。
         * @note 无返回值。
         * @code{.cpp}
         * Jacobi<double> smoother(2, 0.7);
         * @endcode
         */
        explicit Jacobi(JacobiSmrOptions<T> options = {}) : options_(options) {
            if (options.sweeps_ < 1 || !std::isfinite(options.weight_) || options.weight_ <= 0 ||
                options.weight_ >= 2) {
                throw std::invalid_argument("Invalid Jacobi parameters");
            }
        }
        /** @brief 按扫描和权重构造 Jacobi，等价于提供平滑器配置。 */
        explicit Jacobi(int sweeps, T weight = T(2) / T(3)) : Jacobi(JacobiSmrOptions<T>{sweeps, weight}) {}
        /*!
         * @brief 建立带权 Jacobi 的矩阵计划与逆对角。
         *
         * @details
         * 构建与本层矩阵关联的迭代上下文，按规范化的同一系数提取逆对角并检查有限性。准备乘积、输入和当前解所需的工作向量供后续扫描。
         *
         * 矩阵内容变化时必须重新准备；固定权重和扫描次数随平滑配置保存。
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵，合并重复项后各对角非零且倒数有限。
         * @note 本函数无返回值。
         * @throws std::invalid_argument 方阵或对角线条件不满足。
         *
         * @code{.cpp}
         * smoother.setup(a);
         * @endcode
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
         * @brief 从当前近似解执行固定次数带权 Jacobi。
         *
         * @details
         * 保存右端和 x 初值，Core 每轮先在旧迭代值上计算
         * A*x，再逐项使用逆对角对残差作加权校正。每轮的所有自由度使用同一旧乘积。
         *
         * 本操作按计划次数完成，不进行求解收敛判断。完成后将内部解写回调用者向量，以支持 AMG 继续沿其层次运行。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出解。
         * @pre setup 成功，尺寸设备匹配。
         * @note 本函数无返回值。
         * @throws std::logic_error 尚未成功 setup。
         * @throws std::invalid_argument 向量尺寸或设备不匹配。
         *
         * @code{.cpp}
         * smoother.apply(b, x);
         * @endcode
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
         * @brief 拥有一次 setup 对应的所有资源。
         * @code{.cpp}
         * State state(matrix);
         * @endcode
         */
        struct State {
            linalg::IterationContext<T, I> context_; //!< 矩阵快照与持久化库资源。
            Vector<T> inverse_, //!< 逆对角线。
                rhs_, //!< 内部右端项副本。
                x_, //!< 当前近似解。
                product_; //!< 当前近似解的矩阵乘积。
            /*!
             * @brief 分配缓存。
             * @param[in] matrix 输入。
             * @pre 当前设备正确。
             * @note 无返回值。
             * @code{.cpp}
             * State state(matrix);
             * @endcode
             */
            explicit State(const CsrMatrix<T, I>& matrix) :
                context_(matrix), inverse_(matrix.rowCount()), rhs_(matrix.rowCount()), x_(matrix.rowCount()),
                product_(matrix.rowCount()) {}
        };
        JacobiSmrOptions<T> options_; //!< 固定扫描和权重。
        std::unique_ptr<State> state_; //!< setup 成功后建立的独占状态。
    };
} // namespace emberfield
