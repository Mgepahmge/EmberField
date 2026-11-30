/**
 * @file include/Frontend/IO/Case/Case.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 读取并校验热算例 JSON 文档。
 *
 * @details 入口对格式、版本、数值范围及资源预算做受限解析，生成类型化算例定义与诊断。求解和组装随后通过 Backend
 * 内存接口启动。
 */
#pragma once
#include <Backend/Case/Validation.cuh>
#include <Frontend/IO/Case/Document.cuh>
#include <Frontend/ResourceLimits.cuh>
#include <iosfwd>
#include <map>

namespace emberfield::io {
    /**
     * @struct emberfield::io::SourceLocation
     * @brief 配置节点的来源位置，独立于物理模型。
     * @code
     * SourceLocation s{"case.json",1,1};
     * @endcode
     */
    struct SourceLocation {
        std::string source_; //!< 文件名或调用者提供的来源标识。
        std::size_t line_{1}; //!< 一基行号。
        std::size_t column_{1}; //!< 一基列号。
    };
    /**
     * @struct emberfield::io::CaseReadResult
     * @brief 加载结果；非法输入不返回部分定义。
     * @code
     * if(result.definition_) use(*result.definition_);
     * @endcode
     */
    struct CaseReadResult {
        std::optional<CaseDocument> definition_; //!< 完整合法定义。
        problem::Diagnostics diagnostics_; //!< 输入诊断。
        std::map<std::string, SourceLocation> locations_; //!< JSON Pointer到来源位置。
    };
    /*!
     * @brief 从流读取严格UTF-8 JSON，使用随项目分发的picojson。
     *
     * @details 在输入字节和解析资源上限内读取
     * JSON，转换物理区域、边界、求解与输出配置等字段。按输入基目录解释相对路径，保留来源标签供诊断显示。
     *
     * 返回结果在成功时携带类型化定义，可在加载网格后进入 Backend
     * 的绑定流程。解析和静态语义检查产生的诊断可用于定位输入字段。
     *
     * @param[in] input 借用输入流。
     * @param[in] baseDirectory 相对文件路径的绝对基目录。
     * @param[in] source 来源名；允许为空。
     * @param[in] limits 加载限额。
     * @param[in] outputLimits 调用者逐字段输出预算覆盖，在验证算例之前应用。
     * @pre baseDirectory为绝对路径；限额为正。
     * @return 完整定义或诊断；重复键、未知字段、整数精度丢失和非标准JSON均拒绝。
     * @throws std::invalid_argument 非法调用前提；标准分配异常向上传递。
     * @code
     * auto r=readCase(stream,std::filesystem::current_path(),"case.json");
     * @endcode
     */
    [[nodiscard]] CaseReadResult readCase(std::istream& input, const std::filesystem::path& baseDirectory,
                                          std::string source = {}, problem::CaseLimits limits = {},
                                          const problem::OutputLimitOverrides& outputLimits = {});
    /*!
     * @brief 以配置文件所在目录为基准加载，不依赖运行目录解析内部路径。
     *
     * @details 先解析输入路径并以文件自己的父目录作为相对引用基准，再使用同一 JSON
     * 读取入口处理其内容。读取限制和结果发布限制在同一调用中传递给解析。
     *
     * 调用者应检查其中的定义与诊断，再使用已解析的网格路径加载 MSH 文件。
     *
     * @param[in] path 配置路径。
     * @param[in] limits 限额。
     * @param[in] outputLimits 验证前的输出预算覆盖。
     * @pre 限额为正。
     * @return 定义或包含IO_ERROR的诊断；不加载网格、不创建输出目录。
     * @code
     * auto r=loadCase("cases/plate.json");
     * @endcode
     */
    [[nodiscard]] CaseReadResult loadCase(const std::filesystem::path& path, problem::CaseLimits limits = {},
                                          const problem::OutputLimitOverrides& outputLimits = {});
} // namespace emberfield::io
