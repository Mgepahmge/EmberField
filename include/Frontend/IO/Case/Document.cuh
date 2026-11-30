/**
 * @file include/Frontend/IO/Case/Document.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义前端算例文档、网格来源和发布选项。
 *
 * @details 文档整合计算定义、网格来源及文件发布设置，各设置具有各自的相对路径和预算语义。绑定网格后 Backend
 * 只接收计算所需对象。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>
#include <filesystem>
namespace emberfield::io {
    /**
     * @enum OutputEncoding
     * @brief 无压缩VTU编码选择。
     */
    enum class OutputEncoding {
        AppendedRaw, //!< VTU 原始附加二进制。
        Ascii //!< VTU ASCII 文本。
    };
    /**
     * @struct emberfield::io::MeshSource
     * @brief 输入网格文件的定位，不参与Backend绑定。
     * @code
     * MeshSource mesh; mesh.path_="plate.msh";
     * @endcode
     */
    struct MeshSource {
        std::filesystem::path path_; //!< 按配置目录解析的路径。
        std::string format_{"msh"}; //!< 严格协议当前只支持msh。
    };
    /**
     * @struct emberfield::io::PublicationOptions
     * @brief Frontend控制的输出位置、编码和帧调度。
     * @code
     * PublicationOptions output;
     * @endcode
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
     * @brief 用来源及发布数据扩展物理值对象；传给Backend时仅借用物理基类。
     * @code
     * CaseDocument document; auto prepared=prepareCase(document,mesh);
     * @endcode
     */
    struct CaseDocument : problem::CaseDefinition {
        MeshSource mesh_; //!< Frontend读取的网格文件来源。
        PublicationOptions publication_; //!< Frontend发布策略。
        CaseDocument() = default; //!< 构造默认值，无参数、额外约束或返回值。
        /*!
         * @brief 用内存物理定义构造文件文档。
         * @param[in] definition 物理定义值。
         * @pre 来源及发布设置随后补充。
         * @note 无。
         * @code
         * CaseDocument doc(definition);
         * @endcode
         */
        CaseDocument(problem::CaseDefinition definition) : problem::CaseDefinition(std::move(definition)) {}
    };
    /*!
     * @brief 联合校验文件及物理语义。
     * @param[in] document 文件文档。
     * @param[in] limits 校验预算。
     * @pre 正预算。
     * @return 有界诊断，不读取文件。
     * @code
     * auto d=validateDocument(doc);
     * @endcode
     */
    problem::Diagnostics validateDocument(const CaseDocument& document, problem::CaseLimits limits = {});
} // namespace emberfield::io
