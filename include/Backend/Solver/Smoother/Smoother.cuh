/**
 * @file include/Backend/Solver/Smoother/Smoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义从现有近似解继续迭代的平滑器接口。
 *
 * @details 组件在矩阵准备阶段建立可复用状态，随后按调用方安排更新近似解。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>

namespace emberfield {
    /**
     * @class emberfield::Smoother
     * @brief 从调用方提供的近似解出发更新线性系统的解向量。
     *
     * @details setup() 绑定矩阵并准备后续计算需要的状态。apply() 借用右端并原地更新 x。
     * 首次调用前由调用方初始化 x。连续调用可沿用上一次结果。多重网格和单层预条件流程
     * 可以分别准备前、后阶段并独立控制调用次数，组件自身的扫描或迭代预算由其构造配置提供。
     *
     * @par 实现选择
     * IdentitySmoother 验证尺寸与设备并保留近似解。Jacobi 执行固定次数的带权扫描。
     * BlockSorSmoother、BlockSsorSmoother 和 BlockCholeskySmoother 每轮通过完整残差驱动局部块校正。
     * CgSmoother 和 BiCgStabSmoother
     * 执行有限预算的 Krylov 迭代，可在真实残差达标时提前退出。选择阶段时应同时考虑矩阵性质、
     * 平滑器的内部更新规则及整个外层求解的数学要求。
     *
     * @par 所有权与失败边界
     * 实例由独立调用方或所属预条件子持有。独立调用方负责 setup，预条件子负责准备工厂生成的组件。
     * 向量由调用方持有，同一实例上的访问应串行安排。具体实现规定借用期限、别名支持及失败后的状态。
     *
     * @tparam T 系数及向量的实数精度，支持 float 和 double。
     * @tparam I CSR 有符号索引类型。
     *
     * @par 使用示例
     * 调用方持有同设备矩阵、右端以及已初始化的 x，两种实现沿用同一准备和更新流程。
     * @code{.cpp}
     * #include <Backend/Solver/Smoother/Identity.cuh>
     * #include <Backend/Solver/Smoother/Jacobi.cuh>
     * #include <memory>
     *
     * void smoothStage(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, bool enableJacobi) {
     *     std::unique_ptr<emberfield::Smoother<double>> stage;
     *     if (enableJacobi) {
     *         const emberfield::JacobiSmrOptions<double> options{2, 0.75};
     *         stage = std::make_unique<emberfield::Jacobi<double>>(options);
     *     }
     *     else {
     *         stage = std::make_unique<emberfield::IdentitySmoother<double>>();
     *     }
     *     stage->setup(matrix);
     *     stage->apply(rhs, x);
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Smoother {
    public:
        /*!
         * @brief 通过基类释放具体平滑器及其状态。
         */
        virtual ~Smoother() = default;
        /*!
         * @brief 为给定矩阵准备平滑状态。
         *
         * @details 实现按所需动作生成矩阵快照、计划、因子或向量工作区。
         * 同一矩阵的新右端可复用已准备状态。矩阵变化后重新准备。
         * 预条件子在其 setup 中准备工厂提供的平滑器。
         *
         * @param[in] matrix 非空 CSR 方阵，数值约束见具体实现。
         * @pre 矩阵外部写入已完成，同一实例正处于空闲状态。
         * @note 具体实现规定失败时旧状态是否可复用。
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 以当前近似解为初值执行所选平滑动作。
         *
         * @details 可把粗层校正后或前一阶段的近似解传入 x，再把结果交到下一阶段。
         * 扫描次数、提前终止条件及失败行为由具体实现规定。
         *
         * @param[in] rhs 与准备矩阵对应的右端。
         * @param[in,out] x 调用前已初始化的近似解，成功后保存更新结果。
         * @pre 已成功 setup。向量尺寸和设备匹配，外部冲突访问已完成，对同一实例串行调用。
         */
        virtual void apply(const Vector<T>& rhs, Vector<T>& x) = 0;
    };
} // namespace emberfield
