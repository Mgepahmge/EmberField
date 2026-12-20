/**
 * @file include/Frontend/IO/Case/Document.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义热算例文档的网格来源、结果发布选项和联合校验入口。
 *
 * @details
 * CaseDocument 继承内存物理定义并保存 Frontend 所用的路径与帧配置。加载网格后，调用方可经基类引用把计算定义交给
 * Backend，同时保留文档用于结果发布。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <filesystem>

namespace emberfield::io {
    /**
     * @enum OutputEncoding
     * @brief 选择 VTU 数据的无压缩表示。
     */
    enum class OutputEncoding {
        AppendedRaw, //!< VTU 原始附加二进制。
        Ascii //!< VTU ASCII 文本。
    };

    /**
     * @struct emberfield::io::MeshSource
     * @brief 保存输入网格的文件引用和格式。
     *
     * @details
     * 手工构造时可保存相对引用。读入算例后，路径已经基于算例文件目录或流接口的基目录做词法归一化。format_
     * 的有效协议值为 msh。
     */
    struct MeshSource {
        std::filesystem::path path_; //!< 按配置目录解析的路径。
        std::string format_{"msh"}; //!< 严格协议当前只支持msh。
    };

    /**
     * @struct emberfield::io::PublicationOptions
     * @brief 保存结果的目标目录、覆盖策略、VTU 编码与帧计划。
     *
     * @details
     * 默认目录为
     * results，默认使用原始附加二进制编码。稳态要求发布终态，时间间隔和初始帧字段须留空。瞬态的间隔按已接受步号计数，默认每步发布，初始帧默认开启。终态开关允许额外发布未落在间隔上的最后一帧。
     */
    struct PublicationOptions {
        std::filesystem::path directory_{"results"}; //!< 输出目录。
        bool overwrite_{}; //!< 是否允许备份有效旧结果后覆盖。
        std::optional<std::size_t> everySteps_; //!< 瞬态帧间隔。
        std::optional<bool> includeInitial_; //!< 瞬态是否保存初态。
        bool includeFinal_{true}; //!< 是否保存终态，稳态必须为true。
        OutputEncoding encoding_{OutputEncoding::AppendedRaw}; //!< VTU编码。
    };

    /**
     * @struct emberfield::io::CaseDocument
     * @brief 将热计算定义与前端文件引用组合为一个可读写的值对象。
     *
     * @details
     * 基类保存物理、离散、求解及结果字段定义。mesh_ 指定要读取的网格文件，publication_
     * 决定文件发布位置和帧计划。默认构造或从物理定义构造后，可先补齐文件设置再调用 validateDocument()。从 JSON
     * 读入的文档可携带已经解析的绝对路径，序列化会写入当前保存的路径。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::problem::Diagnostics validateCasePaths(
     *     emberfield::problem::CaseDefinition definition,
     *     const std::filesystem::path& meshPath,
     *     const std::filesystem::path& outputDirectory) {
     *     emberfield::io::CaseDocument document(std::move(definition));
     *     document.mesh_.path_ = meshPath;
     *     document.publication_.directory_ = outputDirectory;
     *     return emberfield::io::validateDocument(document);
     * }
     * @endcode
     */
    struct CaseDocument : problem::CaseDefinition {
        MeshSource mesh_; //!< Frontend读取的网格文件来源。
        PublicationOptions publication_; //!< Frontend发布策略。
        CaseDocument() = default; //!< 构造默认值，无参数、额外约束或返回值。

        /*!
         * @brief 以给定物理定义初始化文档，文件设置使用成员默认值。
         * @param[in] definition 移入文档基类的物理定义。
         */
        CaseDocument(problem::CaseDefinition definition) : problem::CaseDefinition(std::move(definition)) {}
    };

    /*!
     * @brief 联合检查内存物理定义及文件发布设置。
     *
     * @details
     * 先调用 Backend 的 validateCase() 汇集物理诊断，再核对路径的文本长度和 NUL
     * 字节、网格格式、输出目录、帧计划及编码。稳态要求省略 everySteps_ 和 includeInitial_ 并开启
     * includeFinal_。指定帧间隔时须为正。路径按当前保存的文本检查，文件是否存在或可写由实际 IO 入口处理。
     *
     * JSON
     * 读取器还会在转换阶段检查必填字段，例如网格路径必须非空。手工构造文档用于写出及再次加载时，应提供有效的网格引用。
     *
     * @param[in] document 待检查的文档值。
     * @param[in] limits 静态校验和诊断容量上限。
     * @return 合并的物理诊断与文件设置诊断。
     * @throws std::invalid_argument 任一资源限额为零。
     */
    problem::Diagnostics validateDocument(const CaseDocument& document, problem::CaseLimits limits = {});
} // namespace emberfield::io
