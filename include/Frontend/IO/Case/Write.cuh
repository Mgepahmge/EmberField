/**
 * @file include/Frontend/IO/Case/Write.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将内存算例文档写为项目约定的 JSON。
 *
 * @details 写出操作把类型化算例、网格来源及发布设置转换为可读的格式，配合输入解析支持存档复用和显式错误处理。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <Frontend/IO/Case/Document.cuh>
namespace emberfield::io {
    /*!
     * @brief 将完整有效配置序列化为JSON。
     * @param[in] definition 已通过validateCase的定义。
     * @pre 定义有效。
     * @return UTF-8 JSON文本，不访问来源文件。资源异常传播。
     * @code
     * auto json=serializeCase(c);
     * @endcode
     */
    std::string serializeCase(const CaseDocument& definition);
} // namespace emberfield::io
