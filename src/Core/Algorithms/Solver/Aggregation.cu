/**
 * @file src/Core/Algorithms/Solver/Aggregation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 匹配及容量受限单点吸收的运算顺序。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#include <Core/Algorithms/Solver/Aggregation.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Memory.cuh>
#include <Core/Operators/Sparse/Aggregation.cuh>
#include <utility>

namespace emberfield::algorithms::solver {
    void matching(int n, const int* rp, const int* ci, const double* values, int rounds, int* mates, int* proposals) {
        for (int round = 0; round < rounds; ++round) {
            EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::pair/matchingRound");
            operators::aggregation::propose(n, rp, ci, values, mates, proposals);
            operators::aggregation::accept(n, proposals, mates);
        }
    }

    void absorbSingletons(int n, int coarse, const int* rp, const int* ci, const double* values, int* map, int* nextMap,
                          int* sizes, int* slots, int* proposals, double* weights) {
        for (int round = 0; round < 2; ++round) {
            EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::aggregateImpl/absorptionRound");
            operators::aggregation::proposeAbsorption(n, rp, ci, values, map, sizes, proposals, weights);
            operators::copyDevice(nextMap, map, static_cast<std::size_t>(n) * sizeof(int));
            operators::aggregation::acceptAbsorption(coarse, rp, ci, sizes, slots, proposals, weights, nextMap);
            std::swap(map, nextMap);
            operators::zeroDevice(sizes, (static_cast<std::size_t>(coarse) + 1) * sizeof(int));
            operators::aggregation::slotMembers(n, map, sizes, slots);
            operators::aggregation::sortMembers(coarse, sizes, slots);
        }
    }
} // namespace emberfield::algorithms::solver
