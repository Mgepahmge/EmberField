/**
 * @file include/Frontend/IO/Case/Write.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 已验证算例的规范JSON回显。
 *
 * @details 在文件协议和内存数据表示之间转换。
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
