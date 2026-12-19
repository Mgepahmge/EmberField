/**
 * @file include/Core/Algorithms/Solver/Chebyshev.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief Chebyshev 半迭代的系数递推、固定轮数平滑及带终止判据的求解。
 *
 * @details 系数递推在主机上生成第一类 Chebyshev 多项式的归一化系数。平滑入口借用矩阵乘法和
 * 逆对角数据，以固定轮数更新近似解。求解入口借用固定预条件动作，逐轮计算真实残差并报告终止状态。
 * 两个入口共用系数递推和设备向量更新原语，工作向量及运算计划由调用方持有。
 * 准备阶段可调用估谱入口，为对角缩放形式计算固定的目标谱段。
 */
#pragma once
#include <Core/Algorithms/Solver/KrylovContracts.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/Operators/Sparse/Chebyshev.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace emberfield::algorithms {
    /**
     * @class emberfield::algorithms::ChebyshevRecurrence
     * @brief 为一次半迭代生成归一化的第一类 Chebyshev 系数。
     *
     * @details 设谱区间中点为 c，半宽为 h。以 h/c 的平方构造递推，避免直接计算 h²。
     * 对非零半宽，精确算术下第 k 次更新后的误差多项式为
     * @f$ P_k(t)=T_k((c-t)/h)/T_k(c/h) @f$，其中 T_k 是第一类 Chebyshev 多项式。
     * 实现只保留前一轮的归一化系数，随迭代轮数增加仍只占用常数空间。
     *
     * @par 状态与退化区间
     * 构造函数接收已校验的区间。每次求解或平滑从第 0 轮开始连续推进。第 0 轮重置递推状态，
     * 后续各轮依赖前一轮结果。端点重合时 h 为零，各轮系数均为 alpha = 1/c、beta = 0，
     * 相当于使用固定步长的 Richardson 更新。
     *
     * @tparam T 实数精度，支持 float 和 double。
     *
     * @par 使用示例
     * @code{.cpp}
     * using namespace emberfield::algorithms;
     * validateChebyshevInterval(0.5, 1.5);
     * ChebyshevRecurrence<double> coefficients(0.5, 1.5);
     * const auto [firstAlpha, firstBeta] = coefficients.next(0);
     * const auto [secondAlpha, secondBeta] = coefficients.next(1);
     * // 第一轮 beta 为零，第二轮开始复用上一方向。
     * @endcode
     */
    template <linalg::Scalar T>
    class ChebyshevRecurrence {
    public:
        /*!
         * @brief 从正谱区间计算中点和归一化半宽。
         *
         * @details 使用 std::midpoint 计算中点，再用区间宽度与中点的比值计算相对半宽。
         * @param[in] lower 已验证的谱下界。
         * @param[in] upper 已验证的谱上界。
         * @pre 调用方已通过 validateChebyshevInterval() 检查端点。
         */
        ChebyshevRecurrence(T lower, T upper) :
            center_(std::midpoint(lower, upper)), widthRatio_(((upper - lower) / center_) / T(2)) {}

        /*!
         * @brief 推进一轮并返回预条件残差与旧方向的系数。
         *
         * @details 设 q 为 h/c，u 为前一轮 alpha 与 c 的乘积。第 0 轮取耦合项 v = 0，
         * 第 1 轮取 v = q²*u/2，此后取 v = q²*u/4。更新 u = 1/(1-v)，返回 alpha = u/c 和
         * beta = v*u。第 1 轮的不同系数来自多项式从零阶到一阶的初始化。
         *
         * @param[in] step 从零开始的轮号。传入零时重新开始。
         * @pre 非零轮号必须紧接上一轮，且使用同一实例。
         * @return 按 alpha、beta 顺序存储的系数对。
         */
        std::pair<T, T> next(int step) {
            const T coupling =
                step == 0 ? T(0) : (step == 1 ? T(0.5) : T(0.25)) * widthRatio_ * widthRatio_ * normalized_;
            normalized_ = T(1) / (T(1) - coupling);
            return {normalized_ / center_, coupling * normalized_};
        }

    private:
        T center_; //!< 谱区间中点。
        T widthRatio_; //!< 半宽与中点之比。
        T normalized_{1}; //!< 前一 alpha 与中点的乘积。
    };

    /*!
     * @brief 校验谱区间端点及递推系数的表示范围。
     *
     * @details 两个端点须有限且满足 0 < lower <= upper。检查 2/c 是否有限，其中 c 为谱区间中点。
     * 在精确算术下归一化残差系数的上界为 2，因而此检查可拒绝中点过小的区间。
     * 区间是否覆盖所需谱段由调用方判断。端点重合时仍适用相同的参数检查。
     *
     * @tparam T 区间端点的实数精度。
     * @param[in] lower 正谱下界。
     * @param[in] upper 不小于下界的谱上界。
     * @throws std::invalid_argument 端点无效或系数不可表示。
     */
    template <linalg::Scalar T>
    void validateChebyshevInterval(T lower, T upper) {
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower <= 0 || upper < lower ||
            !std::isfinite(T(2) / std::midpoint(lower, upper))) {
            throw std::invalid_argument("Invalid Chebyshev spectral interval");
        }
    }

    /*!
     * @brief 为对角缩放 Chebyshev 平滑选择目标谱段。
     *
     * @details 设 D 为 A 的正对角部分。设备规约计算 D⁻¹A 的无穷范数，
     * 即 @f$\max_i\sum_j |a_{ij}|/d_i@f$。精确算术下它界定谱半径。主机给规约结果增加
     * 1% 的浮点计算余量，转为 T 后作为上端点，再乘 fraction 得到下端点。下端点控制多项式的目标谱段，
     * 矩阵的最小特征值无需参与计算。行和上界可能偏宽，影响固定阶数下的衰减效果。
     *
     * @par 复杂度与调用边界
     * 对 n 行、m 个存储系数的矩阵，设备工作量为 O(n + m)，主机只回读一个规约标量。
     * 临时设备工作区由运算入口释放，调用方可缓存返回区间并与同一矩阵的乘法计划配套复用。
     * 本入口校验行数的表示范围和结果区间。矩阵形状、数据有效性及比例范围由调用方保证。
     *
     * @tparam T 矩阵与区间的实数精度。
     * @tparam I CSR 索引类型。
     * @param[in] matrix 有限且非空的规范 CSR 方阵。
     * @param[in] inverse 与矩阵行一一对应的正对角倒数。
     * @param[in] fraction 下端点相对于上界的比例，取 (0, 1)。
     * @pre 已选择矩阵设备，规范 CSR 与同设备逆对角已准备完毕且无并发写入。fraction 有限且位于 (0, 1)。
     * @return 按下端点、上端点顺序存放的有效区间。
     * @throws std::length_error 行数超出设备规约计数范围。
     * @throws std::invalid_argument 区间端点或递推系数无法用 T 表示。
     * @throws CudaError 设备分配、规约或标量回读失败。
     *
     * @code{.cpp}
     * // matrix 已规范化，inverse 是在同一设备上准备好的正对角倒数。
     * const auto [lower, upper] =
     *     emberfield::algorithms::estimateChebyshevSmoothingInterval(matrix, inverse, 0.1);
     * emberfield::algorithms::chebyshevSmooth(3, lower, upper, operations, inverse, rhs, x, product, direction);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    std::pair<T, T> estimateChebyshevSmoothingInterval(const CsrMatrix<T, I>& matrix, const Vector<T>& inverse,
                                                       T fraction) {
        if (matrix.rowCount() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("Chebyshev spectral estimate exceeds device reduction range");
        }
        const double bound = operators::sparse::scaledAbsoluteRowMaximum(
            static_cast<int>(matrix.rowCount()), matrix.rowOffsets().deviceData(), sizeof(I) == 8,
            matrix.deviceValues(), inverse.deviceData());
        const double padded = 1.01 * bound;
        if (!std::isfinite(padded) || padded > static_cast<double>(std::numeric_limits<T>::max())) {
            throw std::invalid_argument("Chebyshev estimated upper bound is not representable");
        }
        const T upper = static_cast<T>(padded);
        const T lower = fraction * upper;
        validateChebyshevInterval(lower, upper);
        return {lower, upper};
    }

    /*!
     * @brief 用逆对角缩放的 Chebyshev 半迭代更新已有近似解。
     *
     * @details 每轮用旧近似解求 Ax，以逆对角缩放残差得到 z = D⁻¹(b − Ax)，
     * 再执行 p ← alpha*z + beta*p 和 x ← x + p。方向更新和解累加与残差缩放在同一个逐点原语中完成。
     * 第一轮 beta 为零，直接覆盖旧方向。再次调用时沿用传入的 x，并重新启动系数递推。
     *
     * @par 谱区间与工作量
     * 端点对应 D⁻¹A 的目标谱段。对称正定系统中，D⁻¹A 与对称缩放矩阵 D⁻¹ᐟ²AD⁻¹ᐟ² 相似。
     * 多重网格平滑可用高端谱段衰减相应误差模态，低端误差留给粗层修正。
     * 每轮执行一次 SpMV 和一次线性复杂度的逐点更新，复用乘积与方向两个向量。
     * 轮次固定，借用操作负责设备执行，本入口不进行残差范数规约或有限性检查。
     *
     * @tparam T 实数精度。
     * @tparam O 借用的乘法与向量更新接口。
     * @param[in] sweeps 固定轮数。非正时各向量保持原样。
     * @param[in] lower 预条件后算子的谱段下界。
     * @param[in] upper 预条件后算子的谱段上界。
     * @param[in,out] ops 已绑定矩阵的设备操作。
     * @param[in] inverse 正对角倒数。
     * @param[in] rhs 右端项。
     * @param[in,out] x 初值和更新解。
     * @param[out] product 至少执行一轮时保存最后一轮更新前的 Ax。
     * @param[out] direction 至少执行一轮时保存最后一轮校正方向。
     * @pre 区间已校验，inverse 与 ops 对应同一矩阵。各向量等长同设备且存储独立。
     * @note 借用操作异常直接传播，解与工作区可能已部分更新。
     *
     * @code{.cpp}
     * // operations 和 inverse 已针对同一矩阵准备，x 保存初值。
     * emberfield::algorithms::chebyshevSmooth(3, lower, upper, operations, inverse, rhs, x, product, direction);
     * // x 保存三轮平滑后的近似解。
     * @endcode
     */
    template <linalg::Scalar T, class O>
        requires requires(O& op, const Vector<T>& in, Vector<T>& out, T weight) {
            { op.multiply(in, out) } -> std::same_as<void>;
            { op.chebyshevUpdate(weight, weight, in, out, out, &in, &in) } -> std::same_as<void>;
        }
    void chebyshevSmooth(int sweeps, T lower, T upper, O& ops, const Vector<T>& inverse, const Vector<T>& rhs,
                         Vector<T>& x, Vector<T>& product, Vector<T>& direction) {
        ChebyshevRecurrence<T> coefficients(lower, upper);
        for (int step = 0; step < sweeps; ++step) {
            const auto [alpha, beta] = coefficients.next(step);
            ops.multiply(x, product);
            ops.chebyshevUpdate(alpha, beta, rhs, direction, x, &inverse, &product);
        }
    }

    /*!
     * @brief 用固定预条件动作执行 Chebyshev 迭代，按真实残差判断终止。
     *
     * @details 先计算真实残差 r = b − Ax 与停止阈值 max(atol, rtol*||b||₂)。每轮向已准备的预条件
     * 动作传入 r 得到 z = Br，然后计算新方向 p ← alpha*z + beta*p 并累加到 x。
     * 更新后从新解重算真实残差。每轮除预条件应用外需要一次融合更新、一次残差计算和一次范数规约。
     * 工作向量在迭代之间复用，算法层借用这些向量和预条件动作。
     *
     * @par 谱条件
     * B 在本次调用期间须为固定线性动作。区间针对 BA，使用独立求解入口时应覆盖其完整正谱。
     * 典型场景中 A 和 B 均为对称正定矩阵。谱覆盖、正定性和预条件算子与原矩阵的一致性由调用方保证。
     *
     * @par 终止和事件
     * 初值达标或迭代预算为零时只评估初值。右端或残差范数非有限时报告 NonFinite，
     * 否则按真实残差是否达标报告 Converged 或 MaxIterations。
     * 按初始、每轮完成、终止的顺序同步发送事件，事件残差均为原系统的真实残差二范数。
     *
     * @tparam T 实数精度。
     * @tparam O 提供残差、范数及融合更新的运算对象。
     * @tparam P 固定的线性预条件动作。
     * @tparam Notify 同步迭代观察回调。
     * @param[in] maxIterations 迭代预算，零仅检查初值。
     * @param[in] rtol 有限相对容差，取 [0, 1)，与右端二范数相乘。
     * @param[in] atol 有限非负绝对容差，与残差二范数同量纲。
     * @param[in] lower 有效正谱下界。
     * @param[in] upper 有效正谱上界。
     * @param[in,out] ops 矩阵操作。
     * @param[in,out] precondition 对同一矩阵准备好的预条件子。
     * @param[in] rhs 右端。
     * @param[in,out] x 初值和终止解。
     * @param[out] residual 退出时的真实残差。
     * @param[out] correction 最后一次预条件应用生成的 Br。未执行迭代时保持原样。
     * @param[out] direction 最后一轮校正方向。未执行迭代时保持原样。
     * @param[in,out] notify 同步且不抛出异常的迭代观察回调。
     * @pre 参数已校验。各向量独立、等长同设备，输入向量的外部写入已完成。
     * @return 终态、完成轮数、真实残差二范数及相对残差。右端范数不大于零时相对残差字段沿用绝对残差。
     * @note 借用操作异常直接传播，解与缓存可能已更新。
     *
     * @code{.cpp}
     * // operations 和 precondition 已为同一系统准备，区间覆盖 BA 的谱。
     * auto observe = [](const emberfield::IterationInfo<double>&) noexcept {};
     * const auto report = emberfield::algorithms::chebyshev(
     *     200, 1e-8, 0.0, lower, upper, operations, precondition, rhs, x, residual, correction, direction, observe);
     * if (report.status_ == emberfield::SolveStatus::Converged) {
     *     // 使用满足真实残差容差的解。
     * }
     * @endcode
     */
    template <linalg::Scalar T, KrylovOperations<T> O, PreconditionAction<T> P, IterationSink<T> Notify>
        requires requires(O& op, const Vector<T>& in, Vector<T>& out, T weight) {
            { op.chebyshevUpdate(weight, weight, in, out, out) } -> std::same_as<void>;
        }
    SolveResult<T> chebyshev(int maxIterations, T rtol, T atol, T lower, T upper, O& ops, P& precondition,
                             const Vector<T>& rhs, Vector<T>& x, Vector<T>& residual, Vector<T>& correction,
                             Vector<T>& direction, Notify& notify) {
        const T normB = ops.norm(rhs);
        const T tolerance = std::max(atol, rtol * normB);
        ops.residual(rhs, x, residual);
        T norm = ops.norm(residual);
        notify({0, norm, tolerance, IterationKind::Initial, ResidualKind::True, {}});

        ChebyshevRecurrence<T> coefficients(lower, upper);
        int iterations = 0;
        while (std::isfinite(normB) && std::isfinite(norm) && norm > tolerance && iterations < maxIterations) {
            const auto [alpha, beta] = coefficients.next(iterations);
            precondition.apply(residual, correction);
            ops.chebyshevUpdate(alpha, beta, correction, direction, x);
            ops.residual(rhs, x, residual);
            norm = ops.norm(residual);
            ++iterations;
            notify({iterations, norm, tolerance, IterationKind::Iteration, ResidualKind::True, {}});
        }

        auto status = SolveStatus::MaxIterations;
        if (!std::isfinite(normB) || !std::isfinite(norm)) {
            status = SolveStatus::NonFinite;
        }
        else if (norm <= tolerance) {
            status = SolveStatus::Converged;
        }
        notify({iterations, norm, tolerance, IterationKind::Final, ResidualKind::True, status});
        return {status, iterations, norm, normB > 0 ? norm / normB : norm};
    }
} // namespace emberfield::algorithms
