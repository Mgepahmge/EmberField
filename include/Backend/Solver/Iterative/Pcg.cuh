/**
 * @file include/Backend/Solver/Iterative/Pcg.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供预条件共轭梯度求解器入口。
 */
#pragma once
#include <Backend/Solver/Iterative/Cg.cuh>

namespace emberfield {
    /** @brief 使用同一 CG 实现提供明确的 PCG 角色名称。 */
    template <linalg::Scalar T, CsrIndex I = int>
    using Pcg = Cg<T, I>;
} // namespace emberfield
