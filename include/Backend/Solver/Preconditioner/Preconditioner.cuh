/**
 * @file include/Backend/Solver/Preconditioner/Preconditioner.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义Preconditioner的独立接口与契约。
 *
 * @details 为线性求解准备或复用数据与执行资源。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
namespace emberfield {
    /**
     * @class emberfield::Preconditioner
     * @brief 定义将残差或右端项映射为预条件向量的多态接口。
     *
     * @details apply
     * 表示将近似逆作用到输入向量。具体实现可用对角缩放、局部块求解或多重网格，以不同的准备时间和存储代价改善迭代。
     *
     * @par 输入与输出
     * setup 根据系数矩阵准备状态。apply 读取 rhs 并覆盖
     * x，输出的旧值与结果无关。尺寸、设备与别名要求由具体实现约束。矩阵改变时按实现契约重新准备。
     *
     * @par 数值契约
     * CG 要求该动作固定、线性且对称正定。BiCGStab
     * 要求一次求解期间动作固定且线性。实现选择须同时考虑求解器、矩阵和预条件配置。
     *
     * @par 所有权
     * 通过独占指针注入的预条件子随求解器释放。独立使用时由调用方持有实例，准备或设备失败由调用方按具体实现处理。
     *
     * @tparam T 矩阵和向量的实数类型。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Backend/Solver/Preconditioner/Identity.cuh。
     * // rhs 和 z 与 matrix 同维、同设备。
     * std::unique_ptr<emberfield::Preconditioner<double>> action =
     *     std::make_unique<emberfield::Identity<double>>();
     * action->setup(matrix);
     * action->apply(rhs, z);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Preconditioner {
    public:
        /*!
         * @brief 多态释放资源，无参数、无额外约束。
         * @note 无返回值。
         * @code
         * p.reset();
         * @endcode
         */
        virtual ~Preconditioner() = default;
        /*!
         * @brief 建立预条件状态。
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵。
         * @note 无返回值。
         * @code
         * p.setup(matrix);
         * @endcode
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 近似求解并覆盖输出。
         * @param[in] rhs 输入。
         * @param[out] x 输出。
         * @pre setup 成功，尺寸设备匹配。
         * @note 无返回值。
         * @code
         * p.apply(rhs, x);
         * @endcode
         */
        virtual void apply(const Vector<T>& rhs, Vector<T>& x) = 0;
    };
} // namespace emberfield
