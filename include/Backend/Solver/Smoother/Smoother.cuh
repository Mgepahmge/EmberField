/**
 * @file include/Backend/Solver/Smoother/Smoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义读写近似解的平滑器接口。
 *
 * @details setup 建立层矩阵的相关状态，apply
 * 使用固定扫描或校正步骤更新调用者的初值。前平滑、后平滑及粗层回退可通过此接口复用独立实例。
 *
 * 调用者按矩阵、设备和扫描需求选择实现，并让借入的输入输出在同步调用完成前有效。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
namespace emberfield {
    /**
     * @class emberfield::Smoother
     * @brief 定义从当前近似解执行有限次平滑扫掠的接口。
     *
     * @details 平滑器是多重网格细层更新的可替换动作。实现决定扫掠次数、权重和矩阵相关数据的组织方式。
     *
     * @par 调用契约
     * setup 为指定系数矩阵准备状态。apply 同时读取和更新 x。x
     * 可以从零开始，也可以传入前一步得到的近似解，两个初值对应不同的平滑结果。
     *
     * @par 复用与控制边界
     * 同一矩阵上的多个平滑阶段可以共享已准备的实例。多重网格调用方决定粗层校正、前后平滑和循环终止，平滑器执行配置的有限扫掠。尺寸、设备、别名及同步规则参照具体实现。
     *
     * @tparam T 稀疏矩阵和向量的实数类型。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Backend/Solver/Smoother/Jacobi.cuh。
     * // x 中保存待平滑的近似解。
     * std::unique_ptr<emberfield::Smoother<double>> smoother = std::make_unique<emberfield::Jacobi<double>>();
     * smoother->setup(matrix);
     * smoother->apply(rhs, x);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Smoother {
    public:
        /*!
         * @brief 多态释放资源，无参数、无额外约束。
         * @note 无返回值。
         * @code{.cpp}
         * smoother.reset();
         * @endcode
         */
        virtual ~Smoother() = default;
        /*!
         * @brief 为给定层矩阵建立可复用的平滑状态。
         *
         * @details
         * 派生实现需要准备与系数有关的算子和本次配置对应的工作向量。加权 Jacobi
         * 保存逆对角，分块校正还准备局部块近似逆。
         *
         * 同一层的多个右端可在成功准备后复用。矩阵发生变化时按具体实现的失败语义重新准备。
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * smoother.setup(matrix);
         * @endcode
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 用固定平滑动作更新输入近似解。
         *
         * @details
         * 区别于预条件子的覆盖式近似逆，平滑入口把 x 的入参作为初值。根据具体动作执行指定扫描或残差校正，并把更新后的 x
         * 交还给外层算法。
         *
         * 调用方负责提供同源的 RHS 与初值，按具体实现限制管理设备、别名及串行访问。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出近似解。
         * @pre setup 成功，尺寸设备匹配。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * smoother.apply(rhs, x);
         * @endcode
         */
        virtual void apply(const Vector<T>& rhs, Vector<T>& x) = 0;
    };
} // namespace emberfield
