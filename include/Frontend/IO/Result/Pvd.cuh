/**
 * @file include/Frontend/IO/Result/Pvd.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将已发布的 VTU 帧编成 VTK 时间序列索引。
 *
 * @details
 * 输出为 UTF-8 Collection 文档，逐帧关联实际时刻与相对路径，可由 ParaView 打开。
 */
#pragma once
#include <filesystem>
#include <ostream>
#include <span>

namespace emberfield::io {
    /**
     * @struct emberfield::io::PvdEntry
     * @brief 保存时间索引中的一条 VTU 文件引用。
     *
     * @details
     * 时刻以秒计。file_ 应相对于索引所在目录，文件就绪由调用方保证。
     */
    struct PvdEntry {
        double time_{}; //!< 实际秒数。
        std::filesystem::path file_; //!< 相对PVD的安全路径。
    };

    /*!
     * @brief 验证帧表并将时间序列写入借用流。
     *
     * @details
     * 帧表须非空，时刻有限且按输入顺序严格递增。路径须唯一且相对，不能含根名、点路径分量、反斜线或冒号。所有条目先校验，再按原顺序写入
     * Collection 的 DataSet 元素，对路径进行 XML 转义。被引用帧的存在性由调用方确认。
     *
     * @param[in,out] stream 借用的输出流，从当前位置写入。
     * @param[in] entries 按时间排列的已完成帧。
     * @throws std::invalid_argument 帧表为空，或时刻、路径及文本无效。
     * @throws std::ios_base::failure 写入失败，流中可能已有部分内容。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void writePublishedSeries(std::ostream& output) {
     *     const emberfield::io::PvdEntry frames[]{
     *         {0.0, "fields/state_0000000000.vtu"},
     *         {0.125, "fields/state_0000000001.vtu"}
     *     };
     *     emberfield::io::writePvd(output, frames);
     * }
     * @endcode
     */
    void writePvd(std::ostream& stream, std::span<const PvdEntry> entries);
} // namespace emberfield::io
