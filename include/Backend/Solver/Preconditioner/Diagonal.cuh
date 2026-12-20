/**
 * @file include/Backend/Solver/Preconditioner/Diagonal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供在 CUDA 设备上应用的正对角预条件子。
 *
 * @details DiagonalPreconditioner 从规范 CSR
 * 提取正对角倒数。准备后只持有倒数和向量工作区，后续应用通过逐项缩放得到校正。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CanonicalCsrSnapshot.cuh>
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
#include <Core/Algorithms/Solver/LocalBlock.cuh>

namespace emberfield {
    /**
     * @class emberfield::DiagonalPreconditioner
     * @brief 以规范矩阵的正对角倒数构造固定的逐项预条件缩放。
     *
     * @details 对每行 i，校正为 rhs[i] / A(i,i)。setup() 先取得规范 CSR 快照，
     * 因此重复对角条目在合并后接受检查。每个对角须为正有限值，并且倒数须有限。正对角缩放本身
     * 对称正定，使用 PCG 时仍须满足其对系数矩阵的要求。
     *
     * @par 准备、应用与复用
     * 准备时在矩阵设备上建立倒数、右端暂存、结果向量及检查状态。原矩阵和准备期的规范快照
     * 在成功后均可释放。对同一矩阵的后续应用复用倒数和工作区。矩阵系数或结构变更后重新准备。
     * apply() 先复制右端，再检查逐项缩放的输入与结果，最后写回输出，支持同向量作为输入和输出。
     *
     * @par 所有权与失败边界
     * 实例独占设备状态，支持移动。重新准备失败保留上次成功的状态。
     * 执行失败可能改变内部缓存。检测到非有限值时在输出复制前退出。同一个实例须串行使用。
     *
     * @par 前后平滑
     * SmootherFactories 可分别配置前后阶段并控制调用次数。空工厂采用恒等平滑，
     * 次数为零时跳过对应阶段。启用前平滑时从零开始，再把原校正作用于剩余残差。
     * 后平滑沿用当前校正和原右端。setup 负责准备平滑器，候选失败保留上次成功状态。
     *
     * @tparam T 系数与向量精度，支持 float 和 double。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 当前 CUDA 设备与输入矩阵及右端的设备一致，右端长度等于矩阵阶数。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Diagonal.cuh>
     * #include <vector>
     *
     * std::vector<double> readDiagonalCorrection(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs) {
     *     emberfield::DiagonalPreconditioner<double> action;
     *     action.setup(matrix);
     *
     *     emberfield::Vector<double> inPlace(rhs);
     *     action.apply(inPlace, inPlace);
     *
     *     std::vector<double> correction(matrix.rowCount());
     *     inPlace.copyToHost(correction);
     *     return correction;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class DiagonalPreconditioner final : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑工厂与调用次数。

        DiagonalPreconditioner() = default; //!< 使用默认恒等前后平滑。

        /*!
         * @brief 保存平滑工厂，等待 setup 建立逆对角。
         * @param[in] factories 前后平滑配置，空工厂对应恒等平滑。
         */
        explicit DiagonalPreconditioner(SmootherFactories factories) : factories_(std::move(factories)) {}

        /*!
         * @brief 释放该实例持有的已准备状态。
         */
        ~DiagonalPreconditioner() override = default;
        DiagonalPreconditioner(const DiagonalPreconditioner&) = delete; //!< 独占可变缓存。
        DiagonalPreconditioner& operator=(const DiagonalPreconditioner&) = delete; //!< 禁止复制。
        /*!
         * @brief 转移最近成功准备的状态。
         * @param[in,out] other 移动来源。转移后应重新准备可用状态。
         */
        DiagonalPreconditioner(DiagonalPreconditioner&& other) noexcept = default;
        /*!
         * @brief 以来源状态替换当前状态并释放旧资源。
         * @param[in,out] other 移动来源。
         * @return 当前对象。
         */
        DiagonalPreconditioner& operator=(DiagonalPreconditioner&& other) noexcept = default;

        /*!
         * @brief 为给定 CSR 方阵准备可复用的预条件动作。
         *
         * @details 验证非空方阵，在所属设备规范化 CSR 并构建候选缓存。设备提取每行的正对角倒数，
         * 检查状态通过后才替换已有状态。准备期矩阵快照在函数退出时释放。
         *
         * 启用的前后平滑器也在候选阶段完成准备，其工厂和 setup 异常向上传播。
         *
         * @param[in] matrix 准备所依据的 CSR 方阵。
         * @pre 矩阵的外部写入已完成，同一实例上的操作串行进行。
         * @throws std::invalid_argument 矩阵形状、系数或规范化后的对角并非正有限值，或其倒数非有限。
         * @throws std::bad_alloc 无法分配主机状态。
         * @throws CudaError CUDA 设备操作失败。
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
            auto stages = iteration::PreconditionerSmoothing<T, I>::prepare(matrix, factories_);
            state_ = std::move(next);
            stages_ = std::move(stages);
        }

        /*!
         * @brief 将已准备的预条件动作作用到输入向量。
         *
         * @details 在准备设备上暂存输入并计算逐项缩放，检查非有限输入和结果后再复制校正。
         * 因此别名调用按进入本函数时的输入执行。
         *
         * 已配置的前后平滑会与原校正组合。组合完成后才复制到输出。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 接收校正量的已分配向量。
         * @pre 已成功 setup。向量长度等于准备时的矩阵阶数，并在同一设备分配。冲突的外部异步访问已结束。
         * @throws std::logic_error 实例尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws std::runtime_error 输入或缩放结果含非有限值。
         * @throws CudaError CUDA 设备操作失败。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::DiagonalPreconditioner::apply", NvtxColor::Magenta);
            if (stages_) {
                stages_->apply(rhs, x,
                               [this](const Vector<T>& input, Vector<T>& output) { applyCorrection(input, output); });
                return;
            }
            applyCorrection(rhs, x);
        }

    private:
        /*!
         * @brief 将原预条件动作作用到右端并覆盖输出。
         * @param[in] rhs 当前校正右端。
         * @param[out] x 已分配的输出校正。
         */
        void applyCorrection(const Vector<T>& rhs, Vector<T>& x) {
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

        /**
         * @struct emberfield::DiagonalPreconditioner::State
         * @brief 持有一次成功准备所需的逆对角、校正缓存及设备身份。
         */
        struct State {
            Vector<T> inverse_, //!< 逆对角线。
                rhs_, //!< 内部输入向量副本。
                result_; //!< 写回前的预条件结果。
            CudaBuffer<int> status_; //!< 单元素校验状态。
            int device_; //!< 所属设备。

            /*!
             * @brief 在当前设备分配三个同长向量与一个状态项。
             * @param[in] n 矩阵阶数。
             * @param[in] device 当前 CUDA 设备编号。
             * @throws CudaError 设备查询或分配失败。
             */
            State(std::size_t n, int device) : inverse_(n), rhs_(n), result_(n), status_(1), device_(device) {}
        };

        std::unique_ptr<State> state_; //!< 最近成功状态，空为未就绪。
        SmootherFactories factories_; //!< 独立前后平滑配置。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 当前成功准备的平滑资源。
    };
} // namespace emberfield
