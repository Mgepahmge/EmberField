/**
 * @file include/Backend/Solver/Preconditioner/Preconditioner.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义迭代线性求解器与预条件实现之间的公共接口。
 *
 * @details Preconditioner
 * 将一次矩阵相关的准备与反复作用于右端的操作分开。具体实现管理矩阵派生资源和校正工作区，外层求解器决定在迭代中如何使用校正。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>

namespace emberfield {
    /**
     * @class emberfield::Preconditioner
     * @brief 定义从输入残差或右端到预条件校正向量的多态接口。
     *
     * @details 调用方可直接创建具体实现并调用 setup()，也可把独占实例交给外层求解器，在求解器
     * 准备系数矩阵时由其调用 setup()。后续 apply() 复用已准备状态，覆盖调用方提供的输出。
     * 同一实例上的准备与应用须串行。矩阵系数或结构改变后，应为新矩阵重新准备。
     *
     * @par 选择实现
     * Identity 提供恒等映射，适合建立未预条件的基线。DiagonalPreconditioner 用正对角缩放。
     * JacobiPreconditioner 在零初值上执行固定次数带权扫描。BlockSor、BlockSsor 和 BlockCholesky
     * 分别按连续行块执行对应的局部动作。
     * 这四个单层实现共用 PreconditionerSmootherFactories，可独立配置前后平滑。Amg 通过多个层次传播校正，
     * 提供自己的分层平滑配置。实际矩阵约束、准备成本与缓存由具体实现规定。
     * 选用 PCG 时，调用方须保证整个预条件动作固定、线性且对称正定。
     *
     * @par 调用方与实现的契约
     * 调用方负责分配与矩阵阶数、设备匹配的向量并协调外部异步访问。校正覆盖输出元素，
     * 与调用前的输出值无关。实现负责管理工作区、报告准备或执行失败，并各自说明
     * 向量别名支持和失败后状态。异常应由外层调用方处理。
     *
     * @tparam T 矩阵与向量的实数精度，支持 float 和 double。
     * @tparam I 满足 CsrIndex 的 CSR 索引类型。
     *
     * @par 使用示例
     * 当前设备与输入矩阵及右端的设备一致，且矩阵满足所选实现的条件。示例选择恒等基线或正对角缩放，
     * 经同一接口准备后返回可继续供外层迭代使用的设备校正。
     * @code{.cpp}
     * #include <Backend/Solver/Preconditioner/Diagonal.cuh>
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     * #include <memory>
     *
     * emberfield::Vector<double> prepareCorrection(
     *     const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs,
     *     bool useDiagonal) {
     *     std::unique_ptr<emberfield::Preconditioner<double>> action;
     *     if (useDiagonal) {
     *         action = std::make_unique<emberfield::DiagonalPreconditioner<double>>();
     *     }
     *     else {
     *         action = std::make_unique<emberfield::Identity<double>>();
     *     }
     *     action->setup(matrix);
     *
     *     emberfield::Vector<double> correction(matrix.rowCount());
     *     action->apply(rhs, correction);
     *     return correction;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Preconditioner {
    public:
        /*!
         * @brief 通过基类指针析构具体实现并释放其资源。
         */
        virtual ~Preconditioner() = default;
        /*!
         * @brief 准备与矩阵绑定的预条件资源。
         *
         * @details 具体实现检查矩阵形状、数值和方法要求，保存后续应用所需的状态。
         * 外层求解器管理预条件子时，在其自身的矩阵准备阶段调用该接口。换用新矩阵后，
         * 再次成功准备才可用于求取对应的校正。
         *
         * @param[in] matrix 非空 CSR 方阵，额外约束见具体实现。
         * @pre 已完成矩阵的外部写入，同一实例正处于空闲状态。
         * @note 准备失败与旧状态是否可以复用，由具体实现规定。
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 用已准备的状态生成校正并覆盖输出。
         *
         * @details 输入可以是外层迭代的残差或独立系统的右端。校正的具体含义和计算成本由实现确定。
         * 调用方在两次调用之间可复用同一输出分配。需要输入输出共用向量时，应查阅实现的别名契约。
         *
         * @param[in] rhs 输入残差或右端项。
         * @param[out] x 已分配的校正向量。
         * @pre setup 已成功。输入和输出与准备矩阵的阶数和设备一致，外部冲突访问已经结束。
         * @note 准备状态、向量验证及执行错误的异常类型见具体实现。
         */
        virtual void apply(const Vector<T>& rhs, Vector<T>& x) = 0;
    };
} // namespace emberfield
