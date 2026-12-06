/**
 * @file include/Frontend/IO/Result/Vtu.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 把热结果快照编码为 VTK 非结构网格。
 *
 * @details
 * 按几何连接顺序写出静态身份数组、节点及单元场和状态元数据。调用方可选文本数组或原始追加二进制。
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
     * @brief 将一个热场快照写成完整的 VTU 文档。
     *
     * @details
     * 写入前检查必需温度、来源身份和静态元数据。温度为以 K
     * 表示的单分量双精度节点场。支持完整一阶三角形和四面体。连接及单元结束偏移使用 Int64。FieldData
     * 保存步骤和采样类别，快照携带时刻时还写入 TimeValue。
     *
     * @par 编码与流状态
     * ASCII 将数值直接写入各 DataArray。AppendedRaw 为各数组预计算字节偏移，在原始追加区以小端 UInt64
     * 载荷长度开头，后接数值字节。偏移从追加区下划线后的首字节计算。接口借用流，归档层可先写临时文件再发布。底层写失败时流可能含部分文档。
     *
     * @param[in,out] stream 借用输出流，二进制文件须以 binary 模式打开。
     * @param[in] snapshot 具有完整网格、来源数组与温度场的快照。
     * @param[in] encoding VTU 数值编码，默认 AppendedRaw。
     * @throws std::invalid_argument 编码、字段、单位或元数据不满足约定。
     * @throws std::domain_error 单元布局没有支持的 VTK 映射。
     * @throws std::length_error 拓扑、字节计数或偏移超出表示范围。
     * @throws std::ios_base::failure 输出流写入失败。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void writeAsciiSnapshot(std::ostream& output, const emberfield::field::FieldSnapshot& snapshot) {
     *     emberfield::io::writeVtu(output, snapshot, emberfield::io::VtuEncoding::Ascii);
     * }
     * @endcode
     */
    void writeVtu(std::ostream& stream, const field::FieldSnapshot& snapshot,
                  VtuEncoding encoding = VtuEncoding::AppendedRaw);
} // namespace emberfield::io
