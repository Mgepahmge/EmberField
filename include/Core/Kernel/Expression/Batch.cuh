/**
 * @file include/Core/Kernel/Expression/Batch.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 用独立线程执行批量表达式求值。
 *
 * @details 批处理 kernel 共享只读程序，按输入下标保存逐项结果。网格配置和完成
 * 同步由 Operator 层处理，本文件只描述设备端分工。
 */
#pragma once
#include <Core/Kernel/Expression/Evaluate.cuh>

namespace emberfield::expression {
    /*!
     * @brief 按网格步幅求值，逐项写入状态和结果。
     *
     * @details 每个线程从自身的一维全局编号开始，每次将下标增加整个网格的线程数，
     * 直到越过批次末尾。每个合法下标由一个线程处理，在对应的输出单元写入完整 Result。
     * 分段查找和解释栈均属于单次求值。线程之间共享程序数据，无需交换操作数或同步。
     * 单个输入的数值错误写入其结果，不影响同批其余输入的求值。
     *
     * @param[in] program 所有线程共享的已准备只读设备程序。
     * @param[in] input 长度至少为 count 的设备输入数组。
     * @param[out] output 长度至少为 count 的设备结果数组，输出下标与输入一一对应。
     * @param[in] count 本批元素数，零时不访问输入输出。
     * @pre 以一维网格和一维线程块启动。视图和数组均可由当前设备访问，在 kernel 完成前有效。
     * 输出不得与输入或程序数组重叠。
     *
     * @see emberfield::operators::expression::evaluateBatch
     */
    __global__ void evaluateBatchKernel(ProgramView program, const double* input, Result* output, std::size_t count) {
        const auto first = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const auto stride = std::size_t(gridDim.x) * blockDim.x;
        for (auto i = first; i < count; i += stride) {
            output[i] = evaluate(program, input[i]);
        }
    }
} // namespace emberfield::expression
