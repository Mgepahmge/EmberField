/**
 * @file include/Frontend/IO/Case/ResourceLimits.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 读取前端资源限额文件并生成各运行阶段的内存配置。
 *
 * @details
 * 流和文件入口共享严格的 JSON 协议。配置可用于限制算例与网格读取、有限元准备、组装以及结果发布。
 */
#pragma once
#include <Frontend/ResourceLimits.cuh>
#include <filesystem>
#include <iosfwd>

/**
 * @brief 资源文件适配层，不向计算模块暴露JSON类型。
 */
namespace emberfield::io {
    /*!
     * @brief 从流读取一份版本为 1 的资源限额文档。
     *
     * @details
     * 从当前位置读取完整 UTF-8 JSON，使用固定的文档解析预算。最多读取 16 MiB、1000000 个值、128 层嵌套和 1 MiB
     * 的单字符串。文本中的 case 分组提供后续算例读取预算，当前资源限额文档仍按固定预算解析。
     *
     * @par 分组与覆盖
     * case、mesh、space、preparation、assembly 和 integration 分别配置相应阶段，缺省字段保留内存配置的默认值。output
     * 中出现的字段作为显式覆盖，在读取算例时应用。各计数须用正整数字面量表示，既要处于有符号 64
     * 位范围内，也要适合目标字段的类型。整数解析保留整数精度。
     *
     * 重复或未知键、非法值、版本错配及多余根内容导致读取失败。错误消息带有问题代码、字段路径及可用于定位的来源信息。全部检查完成后返回组合策略。
     *
     * @param[in,out] input 借用的输入流，从当前位置消费内容。
     * @param[in] source 诊断中附带的来源标识，可为空。
     * @return 独立持有的资源配置。
     * @throws std::runtime_error 流读取、格式、协议或预算校验失败。
     */
    [[nodiscard]] problem::ResourceLimits readResourceLimits(std::istream& input, std::string source = {});
    /*!
     * @brief 从文件加载资源限额，适用于运行算例前构造预算。
     *
     * @details
     * 按本机路径以二进制打开文件，相对路径以进程工作目录为基准。文件名作为诊断来源。成功打开后执行 readResourceLimits()
     * 的全部检查，之后可将 case_ 和 output_ 分别传给算例加载入口。
     *
     * @param[in] path 资源限额文件的本机路径。
     * @return 通过校验的组合策略。
     * @throws std::runtime_error 文件无法打开，或读取与协议校验失败。
     * @see readResourceLimits
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <Frontend/IO/Case/Case.cuh>
     *
     * emberfield::io::CaseReadResult loadWithResourceLimits(
     *     const std::filesystem::path& casePath,
     *     const std::filesystem::path& limitsPath) {
     *     const auto limits = emberfield::io::loadResourceLimits(limitsPath);
     *     return emberfield::io::loadCase(casePath, limits.case_, limits.output_);
     * }
     * @endcode
     */
    [[nodiscard]] problem::ResourceLimits loadResourceLimits(const std::filesystem::path& path);
} // namespace emberfield::io
