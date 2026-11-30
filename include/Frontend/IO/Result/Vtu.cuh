/**
 * @file include/Frontend/IO/Result/Vtu.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 把可视化网格和字段写为 VTK 非结构网格。
 *
 * @details 输出器按网格连接顺序写入坐标、单元、静态数组和动态字段。编码选项区分文本与二进制，并与结果归档的预算协作。
 */
#pragma once
#include <Core/DataStructure/Field/Snapshot.cuh>
#include <ostream>

namespace emberfield::io {
    /**
     * @enum VtuEncoding
     * @brief VTU数值编码，原始追加区使用小端UInt64块头。
     */
    enum class VtuEncoding {
        Ascii, //!< VTU ASCII 文本。
        AppendedRaw //!< VTU 原始附加二进制。
    };
    /*!
     * @brief 写出完整VTU到借用流。
     * @param[in] stream 可写流，二进制文件须binary模式。
     * @param[in] snapshot 完整网格与场。
     * @param[in] encoding 编码方式。
     * @pre 来源数组、温度和单元布局合法。
     * @note 无返回值，不关闭或原子发布流；写失败可能留下部分字节。
     * @throws std::invalid_argument 结构错误；domain_error不支持布局；length_error溢出；ios_base::failure写失败。
     * @code
     * io::writeVtu(stream,frame,io::VtuEncoding::AppendedRaw);
     * @endcode
     */
    void writeVtu(std::ostream& stream, const field::FieldSnapshot& snapshot,
                  VtuEncoding encoding = VtuEncoding::AppendedRaw);
} // namespace emberfield::io
