/**
 * @file include/Backend/Solver/Smoother/Smoother.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义Smoother的独立接口与契约。
 *
 * @details 为线性求解准备或复用数据与执行资源。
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
     * std::unique_ptr<emberfield::Smoother<double>> smoother =
     *     std::make_unique<emberfield::Jacobi<double>>();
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
         * @code
         * smoother.reset();
         * @endcode
         */
        virtual ~Smoother() = default;
        /*!
         * @brief 保存矩阵并建立缓存。
         * @param[in] matrix 系数矩阵。
         * @pre 非空有限值方阵。
         * @note 无返回值。
         * @code
         * smoother.setup(matrix);
         * @endcode
         */
        virtual void setup(const CsrMatrix<T, I>& matrix) = 0;
        /*!
         * @brief 对初值执行平滑。
         * @param[in] rhs 右端项。
         * @param[in,out] x 输入输出近似解。
         * @pre setup 成功，尺寸设备匹配。
         * @note 无返回值。
         * @code
         * smoother.apply(rhs, x);
         * @endcode
         */
        virtual void apply(const Vector<T>& rhs, Vector<T>& x) = 0;
    };
} // namespace emberfield
