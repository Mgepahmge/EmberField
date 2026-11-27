/**
 * @file include/Frontend/Run.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从完整算例到结果目录的正式运行入口。
 *
 * @details 声明普通运行和接收观察者的运行入口。两者使用同一内存算例流程及结果归档。
 */
#pragma once
#include <Core/DataStructure/Case/RunObserver.cuh>
#include <Frontend/ResourceLimits.cuh>
#include <csignal>
#include <filesystem>
namespace emberfield::problem {
    /*!
     * @brief 从算例配置运行稳态或瞬态计算，并将已接受结果发布到指定目录。
     *
     * @details 按输入配置加载网格，验证物理区域并准备内存算例。
     * 进入运行会话后，每个候选步依次组装、求解、投影规定温度并复核真实残差。
     * 复核通过后执行后处理和结果发布，发布成功才向会话提交该步。
     *
     * @par 输出与取消
     * 输出路径覆盖配置中的 output.directory。流程按配置选取保存帧，
     * 并记录诊断及已发布范围。取消在运行流程的安全检查点生效。
     * 已完成发布的数据可用摘要确认，当前候选可能尚未提交。
     *
     * @param[in] input 算例配置的文件路径。
     * @param[in] output 输出目录。
     * @param[in] interrupted 可空的信号标志，非零表示已请求中断。
     * @param[in] limits 各阶段的资源预算，默认值沿用模块原有上限。
     * @pre 当前 CUDA 设备可用，输入文件可读。信号标志须在调用期间有效。
     * @retval 0 完成运行及最终归档。
     * @retval 1 发生资源、执行或输出错误。
     * @retval 2 输入、配置或算例准备失败。
     * @retval 3 候选求解或真实残差复核失败。
     * @retval 130 运行已响应中断请求。
     * @note 会话建立前的错误写入标准错误流。
     *
     * @code{.cpp}
     * const int code = emberfield::problem::runCase("case.json", "results/case");
     * if (code == 0) {
     *     // 打开结果目录中的运行摘要，读取发布的结果。
     * }
     * @endcode
     */
    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted = nullptr, const ResourceLimits& limits = {});
    /*!
     * @brief 使用指定呈现端运行，保留原重载的退出及归档语义。
     * @param[in] input 输入路径。
     * @param[in] output 输出目录。
     * @param[in] interrupted 可空信号标志。
     * @param[in] limits 资源预算。
     * @param[in,out] observer 可空借用观察者，空时使用普通文本。
     * @param[in] control 可空原子取消标志。
     * @pre 同原入口，观察者和控制器覆盖本调用。
     * @return 与原入口相同，Finished在数值资源释放后通知。
     * @code
     * auto code=runCase(input,output,nullptr,limits,&observer,&control);
     * @endcode
     */
    int runCase(const std::filesystem::path& input, const std::filesystem::path& output,
                const volatile std::sig_atomic_t* interrupted, const ResourceLimits& limits, RunObserver* observer,
                RunControl* control);
} // namespace emberfield::problem
