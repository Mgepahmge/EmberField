/**
 * @file include/Frontend/IO/Mesh/Msh.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在中立网格和 Gmsh MSH 格式之间转换。
 *
 * @details
 * 支持按格式分别处理文本与二进制数值，保留可表示的节点、元素块、分类和物理组信息。读取过程受文件与计数限额约束。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <filesystem>
#include <iosfwd>
#include <map>

/**
 * @brief 提供网格格式适配，不把编码或版本状态放入Mesh。
 */
namespace emberfield::io {
    /**
     * @enum MshEncoding
     * @brief MSH输出编码。
     */
    enum class MshEncoding {
        Ascii, //!< ASCII 文本。
        Binary //!< 二进制。
    };
    /**
     * @enum MshVersion
     * @brief 输出格式版本；旧版保留逐单元标签，4.1保留丰富实体元数据。
     */
    enum class MshVersion {
        V22, //!< Gmsh MSH 2.2。
        V41 //!< Gmsh MSH 4.1。
    };
    /**
     * @struct emberfield::io::MshLimits
     * @brief 文件读取的资源限额，可按算例规模显式提高。
     * @code
     * MshLimits limits; limits.maxRecords_=1000000;
     * @endcode
     */
    struct MshLimits {
        std::size_t maxRecords_{100000000}; //!< 单数组最大记录数。
        std::size_t maxBytes_{2147483648ULL}; //!< 整个输入字节上限，阻止无界输入。
    };
    /**
     * @struct emberfield::io::MshSection
     * @brief 保存未知ASCII扩展段，属于文件而不是拓扑。
     * @code
     * MshSection s{"Comments","generated externally\n"};
     * @endcode
     */
    struct MshSection {
        std::string name_; //!< 不含美元符号的段名。
        std::string text_; //!< 不含开始及结束标记的ASCII内容。
    };
    /**
     * @struct emberfield::io::MshDocument
     * @brief 文件文档组合拥有中立网格及兼容性信息。
     * @details Mesh可脱离本类单独构建使用。旧版逐单元标签保留在IO层，
     * 结果场段明确拒绝而不是误认为拓扑。未知ASCII段可保留；未知二进制段拒绝，
     * 因为没有类型信息时无法可靠发现二进制段边界。
     * @code
     * auto document=readMsh(stream); auto& mesh=document.mesh_;
     * @endcode
     */
    struct MshDocument {
        mesh::Mesh mesh_; //!< 经过验证的中立网格。
        std::string sourceVersion_{"4.1"}; //!< 输入格式版本，仅IO使用。
        std::map<mesh::Tag, std::vector<int>> legacyElementTags_; //!< MSH2逐单元原标签。
        std::vector<MshSection> extensions_; //!< 未解释的ASCII文件扩展。
    };
    /*!
     * @brief 解析MSH4.1 ASCII/二进制或MSH2.2 ASCII/二进制。
     *
     * @details
     * 读取格式声明后根据版本、编码及二进制字节序选择解析路径。将输入节点和元素转换为内存拓扑，同时保留文件级分类、物理组及可表示的
     * MSH 标签。
     *
     * 读取过程中按各类限制校验输入及计数。调用者可以把 MshDocument
     * 的网格传给后续绑定，也可以连同保留的文件信息再次序列化。
     *
     * @param[in] input 借用输入流。
     * @param[in] limits 资源限额。
     * @pre 输入满足支持的格式；二进制流不得经过文本换行转换。
     * @return 独立拥有的网格文档；非法或不支持输入抛runtime_error。
     * @code
     * auto document=readMsh(input);
     * @endcode
     */
    MshDocument readMsh(std::istream& input, MshLimits limits = {});
    /*!
     * @brief 将文档写为所选MSH版本，写入前验证可表示性，不静默降级。
     *
     * @details
     * 按请求的编码及版本输出已有网格和文件级信息。写出前核对该格式能表达的节点、元素、分类及物理标签约束，避免把不相容的文档写成可误读的
     * MSH。
     *
     * 流版本借用调用方的输出流。若需要按路径生成文件，saveMsh 提供文件边界和暂存过程。
     *
     * @param[out] output 借用输出流。
     * @param[in] document 网格及文件元数据。
     * @param[out] encoding 输出编码。
     * @param[out] version 目标版本；默认4.1，2.2写出要求可无损保留旧版模型。
     * @pre 输出有效，网格可由目标版本无损表示；遗留标签不得包含不能表示的信息。
     * @note 无返回值；格式约束或流错误抛runtime_error；流写入错误可能已部分输出。
     * @code
     * writeMsh(output,document,MshEncoding::Binary);
     * @endcode
     */
    void writeMsh(std::ostream& output, const MshDocument& document, MshEncoding encoding = MshEncoding::Ascii,
                  MshVersion version = MshVersion::V41);
    /*!
     * @brief 从二进制方式打开的文件加载网格。
     *
     * @details 按二进制模式打开路径，以便将输入原样交给格式探测。无论文件实际采用文本还是二进制编码，均使用 readMsh
     * 的对应解析路径和输入限额。
     *
     * 返回完整 MSH 文档。几何与求解环境由后续 Backend 绑定和准备建立。
     *
     * @param[in] path 文件路径。
     * @param[in] limits 限额。
     * @pre 可读取。
     * @return 独立文档；打开失败抛runtime_error。
     * @code
     * auto d=loadMsh("mesh.msh");
     * @endcode
     */
    MshDocument loadMsh(const std::filesystem::path& path, MshLimits limits = {});
    /*!
     * @brief 保存文件，格式验证完成后才打开目标文件。
     *
     * @details 先将目标版本和编码序列化到内存流，通过后再写入文件。格式不相容时，可在打开输出文件之前由序列化入口报告。
     *
     * 适用于从已读取的文档生成副本，或输出调用方构造的同格式文档。结果文件可能使用文本或二进制编码，由 encoding 决定。
     *
     * @param[out] path 输出路径。
     * @param[in] document 文档。
     * @param[in] encoding 编码。
     * @param[out] version 目标版本，默认4.1。
     * @pre 可写；覆盖现有文件。
     * @note 无返回值，失败抛runtime_error；磁盘写失败可能留下部分文件。
     * @code
     * saveMsh("copy.msh",document);
     * @endcode
     */
    void saveMsh(const std::filesystem::path& path, const MshDocument& document,
                 MshEncoding encoding = MshEncoding::Ascii, MshVersion version = MshVersion::V41);
    /*!
     * @brief 将Gmsh类型编号映射为中立参考单元描述。
     * @param[in] code 文件单元类型。
     * @pre 为具有固定节点连接的已登记类型。
     * @return 描述符；未知或未定义二进制布局的类型抛runtime_error。
     * @code
     * auto type=mshElementType(9);
     * @endcode
     */
    mesh::ElementType mshElementType(int code);
} // namespace emberfield::io
