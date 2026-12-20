/**
 * @file include/Frontend/CLI/CommandLine.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 CLI 查找默认输出根和组装结果目录的路径辅助接口。
 *
 * @details
 * CLI 用实际可执行文件的位置确定默认输出根，并将算例名或用户指定名称转换为单级结果目录。
 */
#pragma once
#include <filesystem>
#include <optional>

namespace emberfield::io {
    /**
     * @brief 查询当前进程实际可执行文件所在目录。
     *
     * @details
     * Windows 通过宽字符模块路径接口读取，保留非 ASCII 路径。其他构建通过 /proc/self/exe
     * 读取并在需要时扩大读取缓冲区。CLI 在未提供输出根时使用该目录。
     *
     * @return 实际可执行文件路径的父目录。
     * @throws std::runtime_error 无法查询模块路径，或 Windows 路径达到缓冲区上限。
     * @throws std::length_error /proc/self/exe 路径超过实现允许的缓冲区大小。
     */
    std::filesystem::path executableDirectory();
    /*!
     * @brief 从输出根和单级目录名生成绝对结果路径。
     *
     * @details
     * 显式名称以 UTF-8 解释，缺省时从输入文件 stem
     * 取得。验证空名、点目录、路径分隔符、控制字符及尾随点和空格。对首个点之前的名称部分忽略 ASCII
     * 大小写检查系统保留名，例如 CON 与 COM1。验证通过后将名称拼接到输出根，并转为词法归一化的绝对路径。
     *
     * 目录创建、符号链接检查和旧结果处理由结果归档负责。
     *
     * @param[in] input 算例文件路径，未指定名称时用于提取 stem。
     * @param[in] root 非空输出根，相对根以进程工作目录解释。
     * @param[in] name 可选 UTF-8 单级目录名。
     * @return 绝对的结果路径。
     * @throws std::invalid_argument 目录名不合法或根为空。
     * @throws std::filesystem::filesystem_error 无法构造绝对路径。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * std::filesystem::path defaultResultPath(const std::filesystem::path& input) {
     *     const auto root = emberfield::io::executableDirectory();
     *     return emberfield::io::outputDirectory(input, root);
     * }
     * @endcode
     */
    std::filesystem::path outputDirectory(const std::filesystem::path& input, const std::filesystem::path& root,
                                          const std::optional<std::string>& name = {});
} // namespace emberfield::io
