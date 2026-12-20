/**
 * @file include/Core/Operators/Expression/Evaluate.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 CUDA 表达式批量求值的启动入口。
 *
 * @details Operator 根据批量大小设置网格，在当前设备的默认流启动求值，并等待结果写完。
 * 程序及输入输出存储由调用方准备，数值状态经 Result 数组返回。
 */
#pragma once
#include <Core/Kernel/Expression/Evaluate.cuh>

/**
 * @namespace emberfield::operators::expression
 * @brief 管理标量表达式批量求值的 CUDA 启动与完成同步。
 */
namespace emberfield::operators::expression {
    /*!
     * @brief 在当前设备上对输入批次执行同步求值。
     *
     * @details 对非空批次，以每块 128 个线程启动一维网格，块数按元素数向上取整并限制为
     * 至多 65535。更长的批次由 kernel 以网格步幅遍历。启动后检查 CUDA 状态，再等待
     * 当前设备默认流完成。正常返回时结果位于调用方提供的设备数组中。
     *
     * @par 错误与结果读取
     * 求值的数值错误逐项写入 Result。不论某一项是否成功，输出顺序均与输入一致。
     * 调用方应逐项检查状态。若 CUDA 启动或同步失败，输出可能未写入或只部分写入，
     * 本次批次的输出不可作为完整结果使用。
     *
     * @param[in] program 已准备的设备程序视图，其指针须能由当前设备访问。
     * @param[in] input 长度至少为 count 的设备输入数组。
     * @param[out] output 长度至少为 count 的设备结果数组。
     * @param[in] count 输入元素数。为零时直接返回，无需有效的程序或数组地址。
     * @pre 非空批次的输入和程序已对默认流可见，输出与输入、程序存储互不重叠，
     * 所有借用资源持续有效直至操作完成。
     * @throws CudaError CUDA 启动检查或默认流同步失败。
     *
     * @see emberfield::expression::evaluateBatchKernel
     */
    void evaluateBatch(emberfield::expression::ProgramView program, const double* input,
                       emberfield::expression::Result* output, std::size_t count);
} // namespace emberfield::operators::expression
