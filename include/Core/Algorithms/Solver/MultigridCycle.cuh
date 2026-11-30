/**
 * @file include/Core/Algorithms/Solver/MultigridCycle.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在借用的层操作上执行 V、W 和 F 循环。
 *
 * @details
 * 算法负责清零、前后平滑、限制、粗求解和延拓校正的顺序。具体层资源与实现由适配器接入，循环类型决定重复访问的层次。
 */
/**
 * @namespace emberfield::algorithms::multigrid
 * @brief 组织多重网格的平滑、限制、粗层求解及延拓顺序。
 */

#pragma once
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Solver/AmgCycle.cuh>
#include <concepts>
#include <cstddef>
#include <stdexcept>
namespace emberfield::algorithms::multigrid {
    /**
     * @brief V 单次递归、W 两次递归、F 嵌套迭代后 V 修正。
     */
    using Cycle = AmgCycle;
    /**
     * @brief 约束独立层运算，不要求继承或特定存储。
     * @details begin 记录访问；clear 清零；coarseSolve 使用当前初值；restrictRhs 限制
     * 原右端；restrictResidual 限制当前残差；prolong 累加粗层解。
     * @code
     * static_assert(CycleOperations<MyHierarchy>);
     * @endcode
     */
    template <class O>
    concept CycleOperations = requires(O& operations, std::size_t level) {
        { operations.isCoarsest(level) } -> std::convertible_to<bool>;
        operations.begin(level);
        operations.clear(level);
        operations.coarseSolve(level);
        operations.preSmooth(level);
        operations.postSmooth(level);
        operations.restrictRhs(level);
        operations.restrictResidual(level);
        operations.prolong(level);
    };
    /*!
     * @brief 调度完整多重网格循环，不分配缓存。
     *
     * @details 进入每层时记录访问，可由调用者指定是否清除该层旧解。遇到最粗层直接调用粗求解。V
     * 循环先在当前层前平滑，把当前残差限制到下一层，递归求误差并延拓累加，最后后平滑。
     *
     * W 循环对下一层递归两次，第二次保留第一次得到的粗解作为初值，两次使用相同粗右端。F
     * 循环每次进入都先清零本层解，向下限制的是原右端；粗层 F 解延拓后，在本层以该结果为初值再做一次 V 校正。
     *
     * 所有层缓存由适配器借用并原地更新。各循环访问路径由层数和循环类型决定，不在此处根据误差停止。层操作抛出异常时，当前周期可能已对部分层写回。
     *
     * @param[in,out] operations 提供层操作和可写近似解、右端及统计的适配器。
     * @throws std::invalid_argument 循环类型不受支持。
     *
     * @param[in] kind 循环类型。
     * @param[in] level 起始层。
     * @param[in] zeroInitial 是否丢弃初值。
     * @pre 层次完整，不可并发访问同一缓存。
     * @note 无返回值。
     * @code
     * executeCycle(Cycle::W,0,operations,true);
     * @endcode
     */
    template <CycleOperations O>
    void executeCycle(Cycle kind, std::size_t level, O& operations, bool zeroInitial = true) {
        EMBERFIELD_NVTX_SCOPE_COLOR(kind == Cycle::F       ? "emberfield::multigrid::cycle/F"
                                        : kind == Cycle::W ? "emberfield::multigrid::cycle/W"
                                                           : "emberfield::multigrid::cycle/V",
                                    emberfield::NvtxColor::Magenta);
        if (kind != Cycle::V && kind != Cycle::W && kind != Cycle::F) {
            throw std::invalid_argument("Unknown AMG cycle");
        }
        operations.begin(level);
        if (zeroInitial || kind == Cycle::F) {
            operations.clear(level);
        }
        if (operations.isCoarsest(level)) {
            operations.coarseSolve(level);
            return;
        }
        if (kind == Cycle::F) {
            operations.restrictRhs(level);
            executeCycle(Cycle::F, level + 1, operations, true);
            operations.prolong(level);
            executeCycle(Cycle::V, level, operations, false);
            return;
        }
        operations.preSmooth(level);
        operations.restrictResidual(level);
        executeCycle(kind, level + 1, operations, true);
        if (kind == Cycle::W) {
            executeCycle(kind, level + 1, operations, false);
        }
        operations.prolong(level);
        operations.postSmooth(level);
    }
} // namespace emberfield::algorithms::multigrid
