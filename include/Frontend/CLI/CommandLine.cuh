/**
 * @file include/Frontend/CLI/CommandLine.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 解释 EmberField 命令行参数。
 *
 * @details 命令行入口把用户给出的算例路径、模式和限额转换为可执行选项。解析结果与运行时数值错误分别处理，Frontend
 * 可以据选项选择普通 CLI 或可用的 TUI。
 */
#pragma once
#include <filesystem>
#include <optional>
namespace emberfield::io {
    /**
     * @brief 查询当前实际可执行文件目录，无参数。
     * @pre 操作系统提供进程路径。
     * @return 绝对目录；无法查询时runtime_error。
     * @code
     * auto root=executableDirectory();
     * @endcode
     */
    std::filesystem::path executableDirectory();
    /*!
     * @brief 构造单一安全输出目录。
     * @param[in] input 配置路径。
     * @param[in] root 根目录。
     * @param[in] name 可选单级目录名，缺省为input.stem()。
     * @pre root非空。
     * @return 绝对规范化root/name；非法名称invalid_argument。
     * @code
     * auto p=outputDirectory("case.json",root,{});
     * @endcode
     */
    std::filesystem::path outputDirectory(const std::filesystem::path& input, const std::filesystem::path& root,
                                          const std::optional<std::string>& name = {});
} // namespace emberfield::io
