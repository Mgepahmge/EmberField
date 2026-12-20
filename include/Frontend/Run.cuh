/**
 * @file include/Frontend/Run.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 CLI 与 TUI 共用的热算例运行入口。
 *
 * @details
 * 入口同步协调算例与网格读取、Backend 会话以及 Frontend
 * 结果归档。两个重载采用同一套退出码和结果提交规则，可选观察者用于接收运行事件。
 */
#pragma once
#include <Core/DataStructure/Case/RunObserver.cuh>
#include <Frontend/ResourceLimits.cuh>
#include <csignal>
#include <filesystem>

namespace emberfield::problem {
    /*!
     * @brief 运行热算例并将进度和诊断交给默认终端呈现器。
     *
     * @details
     * 使用同一运行流程完成输入加载、组装、求解和归档。output
     * 指定本次运行的结果目录，覆盖读入文档中的目录设置。终端呈现器接收阶段消息、诊断和步进度。需要接入界面事件或跨线程请求取消时，可使用带观察者与
     * RunControl 的重载。
     *
     * @param[in] input 算例 JSON 文件的本机路径。文档中的相对网格路径以该文件的父目录解释。
     * @param[in] output 本次运行的目标目录。
     * @param[in] interrupted 可空的信号标志，非零表示请求取消，调用期间须有效。
     * @param[in] limits 输入、准备、组装和输出各阶段的预算。
     * @retval 0 求解与最终归档完成。
     * @retval 1 读取网格、资源准备、执行或文件输出等流程抛出运行异常。
     * @retval 2 算例读取或准备结果中没有有效对象，或瞬态调度预检失败。
     * @retval 3 迭代未收敛或投影后的真实残差未达标，且失败记录已写出。
     * @retval 130 运行在安全检查点响应取消。
     */
    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted = nullptr, const ResourceLimits& limits = {});
    /*!
     * @brief 使用借用的观察者和取消控制器同步运行热算例。
     *
     * @details
     * 先读取配置并应用输出预算覆盖，再加载网格和准备内存模型。完成初始组装后创建归档。稳态执行一次候选求解。瞬态先发布起始状态记录，再按
     * Backend 游标确定的实际步长推进，按发布策略选择保存场帧的步。
     *
     * @par 数值接受、结果发布与时间推进
     * 候选解收敛后，先投影规定温度，再复核真实残差。通过复核后发送 SolveAccepted
     * 并登记接受步。随后完成后处理与发布，成功后才提交 Backend 候选并发送
     * StepCommitted。二者之间发生异常时，归档中的已接受位置可能领先于已持久化位置。可通过 run-summary.json
     * 查询已提交的表格和帧。
     *
     * @par 观察者与取消
     * 运行线程同步调用观察者，报告阶段、元数据和步状态，并将同一观察者用于计算进度及迭代通知。应在回调返回前复制需要保留的事件数据。内层运行返回、相关资源释放后，外层发送
     * Finished，其中包含退出码和总耗时。信号标志或 RunControl
     * 任一请求取消即可在下一次安全检查生效，正在执行的计算或写入可能先完成。
     *
     * @param[in] input 算例文件本机路径。
     * @param[in] output 显式结果目录，覆盖算例的发布目录。
     * @param[in] interrupted 可空信号标志，非零表示请求取消。
     * @param[in] limits 各阶段的资源预算。
     * @param[in,out] observer 借用的观察者，空指针使用默认终端呈现器。
     * @param[in] control 可空的取消控制对象。另一个线程可调用 requestCancel()。
     * @pre CUDA 设备可用。指针指向的对象须在整个调用期间有效。
     * @retval 0 求解与最终归档完成。
     * @retval 1 运行异常，包括网格加载、设备执行和归档错误。
     * @retval 2 算例文档或准备结果无有效对象，或时间调度预检失败。
     * @retval 3 求解或真实残差复核失败，且失败记录已写出。
     * @retval 130 已响应取消。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * int runWithObserver(const std::filesystem::path& input,
     *                     const std::filesystem::path& output,
     *                     const emberfield::problem::ResourceLimits& limits,
     *                     emberfield::problem::RunObserver& observer,
     *                     emberfield::problem::RunControl& control) {
     *     return emberfield::problem::runCase(input, output, nullptr, limits, &observer, &control);
     * }
     * @endcode
     */
    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted, const ResourceLimits& limits, RunObserver* observer,
                RunControl* control);
} // namespace emberfield::problem
