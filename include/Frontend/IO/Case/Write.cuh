/**
 * @file include/Frontend/IO/Case/Write.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将热算例文档转换为 UTF-8 JSON 文本。
 *
 * @details
 * 写出接口把类型化物理定义、网格引用和发布设置编码为项目协议，供存档及后续读取。调用方持有文本，可自行选择写入目标。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Frontend/IO/Case/Document.cuh>

namespace emberfield::io {
    /*!
     * @brief 将算例文档序列化为带缩进的 JSON 文本。
     *
     * @details
     * 先检查物理定义，再将物理字段、路径、发布编码和预算转换为协议字段。路径以通用分隔符的 UTF-8
     * 表示写出，保留文档中的相对或绝对形式。若将带相对路径的文本保存到其他目录，应按该文件的新基准准备路径。
     *
     * @par 表达式字段回写
     * 导热系数、质量比热、体积热容、体热源和边界参数统一写成表达式对象。已准备的函数保留原形参、默认公式
     * 及各段公式，并按原顺序写出成对的区间与公式数组。无限端点写成对应的字符串标记；
     * 无显式分段时省略两个数组。直接由内存 API 设置的常量写作可恢复原数值的默认公式，材料的形参名采用 T，工况采用 t。
     * 合法的变物性定义同样可以序列化，回写过程依据文档校验结果。
     *
     * 瞬态写出帧计划，缺省初始帧和间隔分别写为 true 和 1。计数及其他经过整数编码的字段受有符号 64
     * 位范围限制。结果以文本值返回，文件写入由调用方执行。
     *
     * @param[in] definition 完整的类型化算例文档。
     * @pre 用于重新加载的文档须满足文件协议，包括非空网格路径及合法发布选项。此入口内部调用 validateCase()，可先用
     * validateDocument() 检查文件设置。
     * @return UTF-8 JSON 文本。
     * @throws std::invalid_argument 物理语义校验失败。
     * @throws std::length_error 待写整数超出有符号 64 位范围。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <Frontend/IO/Case/Case.cuh>
     *
     * std::optional<std::string> reserializeLoadedCase(const std::filesystem::path& path) {
     *     const auto loaded = emberfield::io::loadCase(path);
     *     if (!loaded.definition_) {
     *         return std::nullopt;
     *     }
     *
     *     return emberfield::io::serializeCase(*loaded.definition_);
     * }
     * @endcode
     */
    std::string serializeCase(const CaseDocument& definition);
} // namespace emberfield::io
