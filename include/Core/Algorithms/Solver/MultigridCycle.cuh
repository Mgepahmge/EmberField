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
    /**
     * @brief 规定多重网格调度可调用的层操作。
     *
     * @details 层号由调用方的适配器解释。begin 记录一次访问，clear 重置本层近似解，
     * coarseSolve 消费当前右端并更新末层解。前后平滑保留当前近似解作为初值。
     * restrictRhs 和 restrictResidual 分别以原右端或当前残差覆盖下一层右端，
     * prolong 将粗解累加到本层解。可用层号、状态读写和设备顺序由适配器保证。
     *
     * @tparam O 可用层号调用各操作的适配器类型。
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
     * @brief 在调用方已准备的层资源上执行一次 V、W 或 F 循环。
     *
     * @details 每次进入先记一次访问，再按 zeroInitial 清零。F 入口始终清零。
     * 到达末层时直接调用粗解操作并结束本次访问。
     *
     * @par V 与 W 循环
     * 在非末层先前平滑，再把当前残差限制成粗层误差方程的右端。
     * V 递归一次，粗层从零开始。W 对同一粗右端递归两次，第二次从第一次得到的粗解继续。
     * 完成子层递归后，将粗解延拓累加到本层，再做后平滑。
     *
     * @par F 循环与状态
     * 先限制原右端，递归得到粗层初值。将该解延拓到清零后的本层，
     * 再从这份初值在同一层执行 V 校正。这个额外 V 入口也记录一次访问。
     * 递归终点由层次决定。工作向量由适配器提供，递归栈的深度随层数线性增长。
     *
     * @tparam O 满足 CycleOperations 的层操作适配器。
     * @param[in] kind 循环类型。
     * @param[in] level 起始层号。
     * @param[in,out] operations 借出各层右端、解和访问统计的适配器。
     * @param[in] zeroInitial 是否清零进入层的解。F 始终清零。
     * @pre 各层资源匹配，起始层右端已准备，同时对同一层次串行访问。
     * @throws std::invalid_argument kind 不是支持的循环。
     * @note 层操作的异常直接传播，已访问的层可能留下部分更新。
     *
     * @code{.cpp}
     * // operations 已准备首层右端。W 的第二次粗层访问沿用已有粗解。
     * executeCycle(AmgCycle::W, 0, operations, true);
     * @endcode
     */
    template <CycleOperations O>
    void executeCycle(AmgCycle kind, std::size_t level, O& operations, bool zeroInitial = true) {
        EMBERFIELD_NVTX_SCOPE_COLOR(kind == AmgCycle::F       ? "emberfield::multigrid::cycle/F"
                                        : kind == AmgCycle::W ? "emberfield::multigrid::cycle/W"
                                                              : "emberfield::multigrid::cycle/V",
                                    emberfield::NvtxColor::Magenta);
        if (kind != AmgCycle::V && kind != AmgCycle::W && kind != AmgCycle::F) {
            throw std::invalid_argument("Unknown AMG cycle");
        }
        operations.begin(level);
        if (zeroInitial || kind == AmgCycle::F) {
            operations.clear(level);
        }
        if (operations.isCoarsest(level)) {
            operations.coarseSolve(level);
            return;
        }
        if (kind == AmgCycle::F) {
            operations.restrictRhs(level);
            executeCycle(AmgCycle::F, level + 1, operations, true);
            operations.prolong(level);
            executeCycle(AmgCycle::V, level, operations, false);
            return;
        }
        operations.preSmooth(level);
        operations.restrictResidual(level);
        executeCycle(kind, level + 1, operations, true);
        if (kind == AmgCycle::W) {
            executeCycle(kind, level + 1, operations, false);
        }
        operations.prolong(level);
        operations.postSmooth(level);
    }
} // namespace emberfield::algorithms::multigrid
