/**
 * @file include/Backend/Solver/Iterative/Pcg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供预条件共轭梯度的公开类型别名。
 *
 * @details Pcg 复用 Cg 的资源管理、固定预条件动作及真实残差检查。
 */
#pragma once
#include <Backend/Solver/Iterative/Cg.cuh>

namespace emberfield {
    /**
     * @brief 以 PCG 名称公开预条件共轭梯度求解器。
     * @details 与 Cg 使用同一实现，构造接收 PcgSolverOptions 和可选的独占预条件子。
     * @tparam T 系数和向量的实数精度。
     * @tparam I CSR 索引类型。
     * @see emberfield::Cg
     */
    template <linalg::Scalar T, CsrIndex I = int>
    using Pcg = Cg<T, I>;
} // namespace emberfield
