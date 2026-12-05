/**
 * @file include/Backend/Solver/Smoother/Options.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中定义平滑器的参数。
 *
 * @details 各 SmrOptions 仅配置对应平滑器的单次更新动作。
 */
#pragma once
#include <Backend/Solver/Shared/LocalRelaxationMethod.cuh>
#include <Core/DataStructure/Scalar.cuh>
#include <cstddef>
#include <vector>

namespace emberfield {
    /**
     * @struct emberfield::JacobiSmrOptions
     * @brief 控制单次 Jacobi 平滑调用内部的扫描次数和权重。
     *
     * @details 每轮以此权重缩放逆对角乘残差所得的校正。外层可重复调用同一个已准备组件。
     * @tparam T 权重的实数精度。
     */
    template <linalg::Scalar T>
    struct JacobiSmrOptions {
        int sweeps_{2}; //!< 单次调用的扫描次数，默认 2，至少为 1。
        T weight_{T(2) / T(3)}; //!< 有限权重，取 (0, 2)，默认为 2/3。
    };

    /**
     * @struct emberfield::BlockRelaxationSmrOptions
     * @brief 配置块内求解、外层残差校正次数和阻尼。
     *
     * @details localSweeps_ 只控制单向 SOR 动作内部的扫描，outerSweeps_ 控制一次平滑调用
     * 重新计算完整残差并应用局部动作的次数。omega_ 用在块内，damping_ 缩放各次局部校正。
     * 显式分界按相邻位置定义连续块，其覆盖范围和长度在 setup 中验证。
     *
     * @tparam T 松弛权重与阻尼的实数类型。
     */
    template <linalg::Scalar T>
    struct BlockRelaxationSmrOptions {
        LocalRelaxation method_{LocalRelaxation::ForwardSor}; //!< 局部动作，默认 ForwardSor。
        T omega_{1}; //!< 块内有限松弛因子，SOR 与 SSOR 取 (0, 2)，Cholesky 取 1。默认 1。
        int localSweeps_{1}; //!< 单向 SOR 扫描次数，至少为 1。SSOR 和 Cholesky 固定为 1，默认 1。
        std::size_t blockSize_{32}; //!< 自动分块每块行数，取 1 至 128，默认 32。
        std::vector<std::size_t> blockOffsets_; //!< 可选行块边界，非空时 blockSize_ 须保持 32。
        std::size_t maxDeviceBytes_{536870912}; //!< 局部准备中计量的设备字节预算，默认 512 MiB，须为正。
        int outerSweeps_{1}; //!< 每次平滑的完整残差校正次数，至少为 1，默认 1。
        T damping_{1}; //!< 缩放每轮块校正的有限正阻尼，默认 1。
    };

    /**
     * @struct emberfield::CgSmrOptions
     * @brief 配置每次 CG 平滑的预算及真实残差规则。
     *
     * @details 配置在构造时校验。零预算只评估初值，不推进迭代。
     * 相对容差在适配器内固定为零。刷新间隔只控制周期性刷新，候选达标时和退出时也可重算真实残差。
     *
     * @tparam T 绝对残差阈值的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct CgSmrOptions {
        int maxIterations_{2}; //!< 单次调用的迭代预算，默认 2，允许 0。
        T absoluteTolerance_{0}; //!< 有限非负的绝对残差阈值，默认 0。
        int residualRefreshInterval_{50}; //!< 真实残差刷新间隔，默认 50 轮，至少为 1。
    };

    /**
     * @struct emberfield::BiCgStabSmrOptions
     * @brief 配置每次 BiCGStab 平滑的预算及真实残差规则。
     *
     * @details 配置在构造时校验。零预算只评估初值，不推进迭代。
     * 相对容差在适配器内固定为零。刷新间隔只控制周期性刷新，候选达标时和退出时也可重算真实残差。
     *
     * @tparam T 绝对残差阈值的实数精度，支持 float 和 double。
     */
    template <linalg::Scalar T>
    struct BiCgStabSmrOptions {
        int maxIterations_{2}; //!< 单次调用的迭代预算，默认 2，允许 0。
        T absoluteTolerance_{0}; //!< 有限非负的绝对残差阈值，默认 0。
        int residualRefreshInterval_{50}; //!< 真实残差刷新间隔，默认 50 轮，至少为 1。
    };
} // namespace emberfield
