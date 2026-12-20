/**
 * @file src/Frontend/IO/Case/Utf8Path.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在 UTF-8 表示与本机文件路径之间转换。
 *
 * @details 将前端文档中的路径编码转换为 std::filesystem 使用的系统路径，保证 Windows 上的中文或其他非 ASCII
 * 路径可以保留。
 */
/**
 * @namespace emberfield::io::detail
 * @brief IO模块内部的文本编码辅助函数。
 */

#pragma once
#include <filesystem>
#include <string>
#include <string_view>

/**
 * @brief IO模块内部的文本编码辅助函数。 */
namespace emberfield::io::detail {
    /*!
     * @brief 将UTF-8协议或命令行文本解码为原生路径。
     * @param[in] text UTF-8字节序列。
     * @pre 文本已由调用者验证，不含NUL。
     * @return 拥有原生路径字符的值；转换异常传播。
     * @code
     * auto path = pathFromUtf8("mesh.msh");
     * @endcode
     */
    inline std::filesystem::path pathFromUtf8(std::string_view text) {
        return std::filesystem::u8path(text.begin(), text.end());
    }

    /*!
     * @brief 将原生路径编码为使用通用分隔符的UTF-8文本。
     * @param[in] path 原生路径。
     * @pre 无。
     * @return 拥有UTF-8字节的字符串；转换异常传播。
     * @code
     * auto text = pathUtf8(path);
     * @endcode
     */
    inline std::string pathUtf8(const std::filesystem::path& path) {
        const auto text = path.generic_u8string();
        return {text.begin(), text.end()};
    }
} // namespace emberfield::io::detail
