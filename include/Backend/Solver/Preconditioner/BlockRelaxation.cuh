/**
 * @file include/Backend/Solver/Preconditioner/BlockRelaxation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 GPU 分块近似逆及其局部求解选项。
 *
 * @details 组件把矩阵按有序连续区间分块，准备局部 CSR、逆对角及可选 Cholesky
 * 因子。每次应用从零得到局部预条件结果，支持配置的扫描方向和松弛参数。
 *
 * 块外耦合由外层迭代处理，局部动作沿用相应数学条件和预算。相同矩阵的多个输入可顺序复用工作区。
 */
#pragma once
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Backend/Solver/Shared/LocalRelaxation.cuh>
#include <cmath>

namespace emberfield {
    /**
     * @struct emberfield::BlockRelaxationPreOptions
     * @brief 保存分块、固定扫描及资源预算，默认使用一次完整SGS动作。
     * @tparam T 标量。
     * @code{.cpp}
     * BlockRelaxationPreOptions<double> o;
     * o.blockSize_ = 16;
     * @endcode
     */
    template <linalg::Scalar T>
    struct BlockRelaxationPreOptions {
        LocalRelaxation method_{LocalRelaxation::Ssor}; //!< 固定局部动作。
        T omega_{1}; //!< SOR/SSOR松弛因子，有限且0<omega<2；Cholesky必须为1。
        int localSweeps_{1}; //!< SOR固定单向扫描次数；SSOR/Cholesky必须为1。
        std::size_t blockSize_{32}; //!< 连续分块行数1..128，末块可短。
        std::vector<std::size_t> blockOffsets_; //!< 可选连续分界；使用时blockSize必须保持默认32。
        std::size_t maxDeviceBytes_{536870912}; //!< 候选状态增量预算；旧状态并存及库内部临时资源不在硬上限内。
    };
    template <linalg::Scalar T>
    using BlockRelaxationOptions = BlockRelaxationPreOptions<T>; //!< 兼容原有局部预条件调用。

    /**
     * @class emberfield::BlockRelaxation
     * @brief 用局部串行松弛或直接求解构造块Jacobi型近似逆，独占状态。
     * @tparam T 标量。
     * @tparam I CSR索引。
     * @details apply从零覆盖输出，固定线性，不读取其它块正在更新的值。SSOR要求完整输入数值对称、
     * 正对角且0<omega<2；其块动作SPD不代表完整A正定。Cholesky要求每块对称正定。
     * 单向SOR通常非对称，不适用于标准CG。setup成功后来源可修改/销毁；失败保留旧状态。
     * 支持rhs/x别名和全部内存策略；同实例不并发。apply复用设备资源，仅下载小状态。
     * @code{.cpp}
     * BlockRelaxation<double> p;
     * p.setup(a);
     * p.apply(r, z);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class BlockRelaxation final : public Preconditioner<T, I> {
    public:
        /*!
         * @brief 保存并校验固定选项。
         * @param[in] options 配置。
         * @pre 合法枚举、正扫描数与预算、块行数1..128。
         * @note 无返回值。
         * @code{.cpp}
         * BlockRelaxation<double> p(options);
         * @endcode
         */
        explicit BlockRelaxation(BlockRelaxationPreOptions<T> options = {}) :
            resources_({options.method_, options.omega_, options.localSweeps_, options.blockSize_,
                        std::move(options.blockOffsets_), options.maxDeviceBytes_}) {}
        /*!
         * @brief RAII释放，无参数无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * {
         *     BlockRelaxation<double> p;
         * }
         * @endcode
         */
        ~BlockRelaxation() override = default;
        BlockRelaxation(const BlockRelaxation&) = delete; //!< 禁止复制可变执行状态。
        BlockRelaxation& operator=(const BlockRelaxation&) = delete; //!< 禁止复制赋值。
        /*!
         * @brief 转移状态。
         * @param[in] other 来源，随后未就绪。
         * @pre 无并发。
         * @note 无返回值。
         * @code{.cpp}
         * auto p2 = std::move(p);
         * @endcode
         */
        BlockRelaxation(BlockRelaxation&& other) noexcept = default;
        /*!
         * @brief 转移赋值。
         * @param[in] other 来源。
         * @pre 无并发。
         * @return 当前对象。
         * @code{.cpp}
         * p2 = std::move(p);
         * @endcode
         */
        BlockRelaxation& operator=(BlockRelaxation&& other) noexcept = default;
        /*!
         * @brief 把系数矩阵准备成固定局部块近似逆。
         *
         * @details
         * 验证非空方阵并冻结规范快照。将默认连续分块或用户提供的边界传给局部执行器，提取块内 CSR
         * 和有效逆对角；对称动作还要检查输入对称性， 分解动作需通过因子检查。
         *
         * 工作区和局部矩阵属于新候选，资源预算覆盖构建与应用。候选成功后才整体提交，调用者修改原矩阵需重新 setup
         * 才参与计算。
         * @param[in] matrix 有限非空方阵。
         * @pre 对角有效，SSOR/Cholesky还满足相应对称约束。
         * @note 本函数无返回值。
         * @throws std::invalid_argument 输入、分块或数值条件非法。
         * @throws std::length_error 索引/字节溢出或超预算。
         *
         * @code{.cpp}
         * p.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxation::setup", NvtxColor::Magenta);
            resources_.setup(matrix);
        }

        /*!
         * @brief 用固定的局部块动作从右端生成预条件向量。
         *
         * @details
         * 从当前准备状态取得块内数据和设备资源。各块从零开始执行所配置的正扫、反扫、对称松弛或因子求解；块外项由调用者的全局迭代处理。
         *
         * 内部输入及解使用独立缓存，所以外部 rhs 和 x 可引用同一对象。设备结果通过有限性检查后才复制回
         * x，输出策略和逻辑长度由调用方保持。
         * @param[in] rhs 输入残差。
         * @param[out] x 输出，可别名。
         * @pre setup成功，尺寸设备匹配，输入有限。
         * @note 本函数无返回值。
         * @throws std::logic_error 尚未setup。
         * @throws std::runtime_error 数值非有限。
         *
         * @code{.cpp}
         * p.apply(r, z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::BlockRelaxation::apply", NvtxColor::Magenta);
            resources_.apply(rhs, x);
        }

    private:
        iteration::LocalRelaxationResources<T, I> resources_; //!< 局部块计划与校正资源。
    };
} // namespace emberfield
