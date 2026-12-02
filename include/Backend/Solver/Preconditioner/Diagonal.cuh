/**
 * @file include/Backend/Solver/Preconditioner/Diagonal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供基于正对角倒数的设备预条件子。
 *
 * @details setup 在规范快照上提取正、有限且倒数可表示的对角项，建立所属设备上的状态与工作向量。apply
 * 对输入逐项缩放，待结果核验后复制到输出。
 *
 * 正对角为 CG 所需的正定预条件动作提供条件。原矩阵变化后应重建对角状态。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Core/Algorithms/Solver/LocalBlock.cuh>


namespace emberfield {
    /**
     * @class emberfield::DiagonalPreconditioner
     * @brief 从正对角构造固定SPD缩放，apply覆盖输出且允许别名。
     * @tparam T 精度。
     * @tparam I 索引。
     * @details setup失败保留旧状态，来源随后可销毁。
     * 不认证完整矩阵SPD，同实例不可并发。
     * @code{.cpp}
     * DiagonalPreconditioner<double> p;
     * p.setup(a);
     * p.apply(r, z);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class DiagonalPreconditioner final : public Preconditioner<T, I> {
    public:
        /*!
         * @brief 创建空状态，无参数无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * DiagonalPreconditioner<double> p;
         * @endcode
         */
        DiagonalPreconditioner() = default;
        /*!
         * @brief RAII释放，无参数无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * {
         *     DiagonalPreconditioner<double> p;
         * }
         * @endcode
         */
        ~DiagonalPreconditioner() override = default;
        DiagonalPreconditioner(const DiagonalPreconditioner&) = delete; //!< 独占可变缓存。
        DiagonalPreconditioner& operator=(const DiagonalPreconditioner&) = delete; //!< 禁止复制。
        /*!
         * @brief 转移缓存。
         * @param[in] other 来源随后未就绪。
         * @pre 无并发。
         * @note 无返回值。
         * @code{.cpp}
         * auto q = std::move(p);
         * @endcode
         */
        DiagonalPreconditioner(DiagonalPreconditioner&& other) noexcept = default;
        /*!
         * @brief 转移赋值。
         * @param[in] other 来源。
         * @pre 无并发。
         * @return 当前对象。
         * @code{.cpp}
         * q = std::move(p);
         * @endcode
         */
        DiagonalPreconditioner& operator=(DiagonalPreconditioner&& other) noexcept = default;
        /*!
         * @brief 在规范 CSR 上准备有限的正对角倒数。
         *
         * @details
         * 冻结独立快照，在所属设备提取每一行的正对角并核对倒数可表示。候选还分配右端和结果暂存，供反复应用并保护原输出。
         *
         * 正对角使对应线性缩放满足正定预条件的一个构造条件。只有候选准备成功后才改变活跃状态，系数变动时重新准备倒数。
         * @param[in] matrix 非空有限方阵。
         * @pre 规范化后对角严格正。
         * @note 本函数无返回值。
         * @throws std::invalid_argument 条件不满足。
         *
         * @code{.cpp}
         * p.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::DiagonalPreconditioner::setup", NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
            auto frozen = linalg::detail::freezeCanonical(matrix);
            auto next = std::make_unique<State>(matrix.rowCount(), matrix.rowOffsets().deviceId());
            const auto& a = frozen.matrix();
            algorithms::local::positiveDiagonal(a.rowCount(), a.rowOffsets().deviceData(),
                                                a.columnIndices().deviceData(), a.deviceValues(), sizeof(I) == 8,
                                                next->inverse_.deviceData(), next->status_.deviceData());
            state_ = std::move(next);
        }
        /*!
         * @brief 将逆对角逐项作用于当前输入。
         *
         * @details
         * 先验证长度和设备，保存 rhs
         * 到内部缓冲，再调用设备缩放并回读错误状态。仅当所有项均有限时，才将内部结果复制到目标向量。
         *
         * 输入与输出允许别名，保留 x 的内存策略与地址。设备状态缓冲由实例复用，调用者须串行调用同一个预条件子。
         * @param[in] rhs 有限输入。
         * @param[in] x 覆盖输出。
         * @pre setup成功，尺寸设备匹配。
         * @note 本函数无返回值。
         * @throws std::logic_error 未setup。
         * @throws std::runtime_error 非有限结果。
         *
         * @code{.cpp}
         * p.apply(r, z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::DiagonalPreconditioner::apply", NvtxColor::Magenta);
            if (!state_) {
                throw std::logic_error("Diagonal preconditioner requires setup");
            }
            auto& s = *state_;
            iteration::validateVectors(s.inverse_.size(), s.device_, rhs, x);
            linalg::detail::OperationScope scope(s.device_);
            s.rhs_.copyDataFrom(rhs);
            algorithms::local::applyDiagonal(s.inverse_.size(), s.inverse_.deviceData(), s.rhs_.deviceData(),
                                             s.result_.deviceData(), s.status_.deviceData());
            x.copyDataFrom(s.result_);
        }

    private:
        /**
         * @struct emberfield::DiagonalPreconditioner::State
         * @brief 拥有逆对角及复用缓存。
         * @code{.cpp}
         * State s(n, device);
         * @endcode
         */
        struct State {
            Vector<T> inverse_, //!< 逆对角线。
                rhs_, //!< 内部输入向量副本。
                result_; //!< 写回前的预条件结果。
            CudaBuffer<int> status_; //!< 单元素校验状态。
            int device_; //!< 所属设备。
            /*!
             * @brief 分配状态。
             * @param[in] n 长度。
             * @param[in] device 所属设备。
             * @pre 当前设备一致。
             * @note 无返回值。
             * @code{.cpp}
             * State s(n, device);
             * @endcode
             */
            State(std::size_t n, int device) : inverse_(n), rhs_(n), result_(n), status_(1), device_(device) {}
        };
        std::unique_ptr<State> state_; //!< 最近成功状态，空为未就绪。
    };
} // namespace emberfield
