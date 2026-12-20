/**
 * @file include/Backend/Solver/Preconditioner/Identity.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供恒等预条件动作。
 *
 * @details Identity 验证输入矩阵后只保存阶数与设备。应用时直接将右端复制到校正向量，可用于外层迭代的未预条件基线。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/PreconditionerSmoothing.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <cmath>

namespace emberfield {
    /**
     * @class emberfield::Identity
     * @brief 经统一预条件接口返回与输入相同的校正向量。
     *
     * @details setup() 检查非空方阵，把存储的系数复制到主机并逐项检查有限性。
     * 默认配置成功后只保存阶数和设备。准备结束可释放输入矩阵。apply() 验证向量后复制输入，
     * 支持同一个向量作为输入和输出，此时底层自复制直接返回。
     *
     * @par 状态与适用范围
     * 同一次准备可供同设备、同阶数的多组右端复用。重新准备失败时仍保留上次成功记录。
     * 该动作不依赖对角结构，也不为外层求解器提供矩阵性质保证。调用时应满足外层算法自身的前提。
     * 默认配置只保存阶数和设备。配置平滑后，实例额外持有准备好的阶段和设备工作区。实例可移动，独占其平滑状态。
     *
     * @par 前后平滑
     * SmootherFactories 可分别配置前后阶段并控制调用次数。空工厂采用恒等平滑，
     * 次数为零时跳过对应阶段。启用前平滑时从零开始，再把原校正作用于剩余残差。
     * 后平滑沿用当前校正和原右端。setup 负责准备平滑器，候选失败保留上次成功状态。
     *
     * @tparam T 实数精度，支持 float 和 double。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 调用方在当前设备持有矩阵和两组右端。一次准备后依次复用同一校正缓冲区，每次把结果复制到主机。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     * #include <array>
     * #include <vector>
     *
     * std::array<std::vector<double>, 2> copyIdentityCorrections(
     *     const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& first,
     *     const emberfield::Vector<double>& second) {
     *     emberfield::Identity<double> action;
     *     action.setup(matrix);
     *     emberfield::Vector<double> correction(matrix.rowCount());
     *
     *     std::array<std::vector<double>, 2> output;
     *     output[0].resize(matrix.rowCount());
     *     output[1].resize(matrix.rowCount());
     *     action.apply(first, correction);
     *     correction.copyToHost(output[0]);
     *     action.apply(second, correction);
     *     correction.copyToHost(output[1]);
     *     return output;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Identity final : public Preconditioner<T, I> {
    public:
        using SmootherFactories = PreconditionerSmootherFactories<T, I>; //!< 前后平滑工厂与调用次数。

        Identity() = default; //!< 使用默认恒等前后平滑。

        /*!
         * @brief 保存独立的前后平滑配置。
         * @param[in] factories 前后平滑配置，空工厂对应恒等平滑。
         */
        explicit Identity(SmootherFactories factories) : factories_(std::move(factories)) {}

        Identity(Identity&& other) noexcept : Identity() { *this = std::move(other); }

        Identity& operator=(Identity&& other) noexcept {
            if (this != &other) {
                size_ = std::exchange(other.size_, 0);
                device_ = std::exchange(other.device_, -1);
                factories_ = std::move(other.factories_);
                stages_ = std::move(other.stages_);
            }
            return *this;
        }

        /*!
         * @brief 为给定 CSR 方阵准备可复用的预条件动作。
         *
         * @details 先验证非空方阵，再检查系数缓冲区的全部值。主机复制和有限性检查均成功后，
         * 才记录新阶数和设备。异常发生时上次记录仍有效。
         *
         * 启用的前后平滑器也在候选阶段完成准备，其工厂和 setup 异常向上传播。
         *
         * @param[in] matrix 准备所依据的 CSR 方阵。
         * @pre 矩阵的外部写入已完成，同一实例上的操作串行进行。
         * @throws std::invalid_argument 输入为空、非方阵或存在非有限系数。
         * @throws std::bad_alloc 分配主机暂存失败。
         * @throws CudaError CUDA 设备操作失败。
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Identity::setup", emberfield::NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            for (const T value : linalg::detail::hostCopy(matrix.values())) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Nonfinite identity setup matrix");
                }
            }
            auto stages = iteration::PreconditionerSmoothing<T, I>::prepare(matrix, factories_);
            size_ = matrix.rowCount();
            device_ = matrix.rowOffsets().deviceId();
            stages_ = std::move(stages);
        }

        /*!
         * @brief 将已准备的预条件动作作用到输入向量。
         *
         * @details 执行完整向量复制，目标继续使用原来的内存策略和地址。支持输入输出别名。
         * 本动作直接传递输入值。
         *
         * 已配置的前后平滑会与原校正组合。组合完成后才复制到输出。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 接收校正量的已分配向量。
         * @pre 已成功 setup。向量长度等于准备时的矩阵阶数，并在同一设备分配。冲突的外部异步访问已结束。
         * @throws std::logic_error 实例尚未准备。
         * @throws std::invalid_argument 向量长度或设备不匹配。
         * @throws CudaError CUDA 设备操作失败。
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Identity::apply", emberfield::NvtxColor::Magenta);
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
            if (!size_) {
                throw std::logic_error("Identity requires setup");
            }
            iteration::validateVectors(size_, device_, rhs, x);
            x.copyDataFrom(rhs);
        }

        std::size_t size_{}; //!< 已校验方阵的维度，零表示未初始化。
        int device_{-1}; //!< 所属设备。
        SmootherFactories factories_; //!< 独立前后平滑配置。
        std::unique_ptr<iteration::PreconditionerSmoothing<T, I>> stages_; //!< 当前成功准备的平滑资源。
    };
} // namespace emberfield
