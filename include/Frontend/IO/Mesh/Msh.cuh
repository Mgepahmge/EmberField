/**
 * @file include/Frontend/IO/Mesh/Msh.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在 Gmsh MSH 文件和 EmberField 网格文档之间转换。
 *
 * @details
 * 读取入口识别 MSH 2.2 和 4.1 的 ASCII
 * 与二进制编码。写出入口按目标协议检查可表示的网格信息。文档保留原版本、遗留元素标签和文本扩展，计算层可单独使用其中的网格。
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
     * @brief 限制 MSH 输入字节数及解析数组的记录数。
     *
     * @details
     * maxBytes_ 在缓冲输入时累计，maxRecords_
     * 用于检验文件声明的计数和受检数组规模。根据网格规模选择这两项，分别约束文件读入与记录展开。
     */
    struct MshLimits {
        std::size_t maxRecords_{100000000}; //!< 单数组最大记录数。
        std::size_t maxBytes_{2147483648ULL}; //!< 整个输入字节上限，阻止无界输入。
    };

    /**
     * @struct emberfield::io::MshSection
     * @brief 保存未知 ASCII 段的名称和正文。
     *
     * @details
     * 名称及正文用于重新生成开始和结束标记。读取器将正文按行收集并保存换行。含扩展段的文档应选择 ASCII 写出。
     */
    struct MshSection {
        std::string name_; //!< 不含美元符号的段名。
        std::string text_; //!< 不含开始及结束标记的ASCII内容。
    };

    /**
     * @struct emberfield::io::MshDocument
     * @brief 按值持有中立网格和重新写出时可用的文件信息。
     *
     * @details
     * Mesh 保留外部标签，连接关系使用连续节点索引。legacyElementTags_ 以元素原标签为键，保留 MSH 2.2
     * 的原始标签序列。extensions_ 保存未解释的 ASCII 段。sourceVersion_ 记录来源，写出版本由调用时显式选择。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void copyMeshAsAscii(const std::filesystem::path& input,
     *                      const std::filesystem::path& output) {
     *     using namespace emberfield::io;
     *     const auto document = loadMsh(input);
     *     const auto version = document.sourceVersion_ == "2.2" ? MshVersion::V22 : MshVersion::V41;
     *     saveMsh(output, document, MshEncoding::Ascii, version);
     * }
     * @endcode
     */
    struct MshDocument {
        mesh::Mesh mesh_; //!< 经过验证的中立网格。
        std::string sourceVersion_{"4.1"}; //!< 输入格式版本，仅IO使用。
        std::map<mesh::Tag, std::vector<int>> legacyElementTags_; //!< MSH2逐单元原标签。
        std::vector<MshSection> extensions_; //!< 未解释的ASCII文件扩展。
    };

    /*!
     * @brief 从流读取完整的 MSH 2.2 或 4.1 网格文档。
     *
     * @details
     * 先在字节上限内收集输入，再识别 MeshFormat
     * 中的版本、编码及宽度。二进制路径根据字节序标记决定是否交换多字节字段。Nodes 和 Elements
     * 为必需段。支持的实体、物理组、周期、分区、幽灵和参数化信息按各段协议读取。未知 ASCII
     * 段保存在文档中，未知二进制段及结果场段会被拒绝。
     *
     * @par 编号及校验
     * 按读入次序为节点建立原标签到连续索引的映射。元素连接和周期节点对据此转换，重复节点标签或无法解析的引用导致读取失败。构造
     * Mesh 时继续检查中立网格的不变量，全部通过后返回独立文档。
     *
     * @param[in,out] input 借用的输入流，从当前位置读取。二进制输入须保留原字节。
     * @param[in] limits 输入总字节数和解析记录数预算。
     * @return 持有网格、原版本及可保留文件信息的文档。
     * @throws std::runtime_error 输入损坏、格式不受支持、超出预算或网格校验失败。
     * @throws std::ios_base::failure 启用流异常时，底层读取异常可传播。
     */
    MshDocument readMsh(std::istream& input, MshLimits limits = {});
    /*!
     * @brief 依据指定协议编码网格文档，再向借用流写出。
     *
     * @details
     * 默认写出 ASCII 4.1。4.1
     * 要求节点和元素分类可明确表达，存在旧版逐单元物理组或额外属性时，须先完成可保真的实体转换。2.2
     * 要求标签和连接落在旧版表示范围，并对旧版无法保留的节点分类、实体结构和分区等信息报告错误。2.2
     * 写出会重新解码候选并核对网格及遗留标签的保真性。
     *
     * 未知扩展段只允许
     * ASCII。编码先在内存中生成，格式验证失败不会把候选写入目标流。实际写流失败时，调用方可能已收到部分字节。
     *
     * @param[in,out] output 借用的输出流。二进制输出须保留原字节。
     * @param[in] document 已构建网格及其文件元数据。
     * @param[in] encoding 目标编码。
     * @param[in] version 目标版本。
     * @throws std::runtime_error 编码、版本、元数据表示或写流失败。
     * @throws std::ios_base::failure 启用流异常时，底层写入异常可传播。
     */
    void writeMsh(std::ostream& output, const MshDocument& document, MshEncoding encoding = MshEncoding::Ascii,
                  MshVersion version = MshVersion::V41);
    /*!
     * @brief 以二进制模式打开路径并委托流入口解析。
     *
     * @details
     * ASCII
     * 文件也经同一打开方式读取，编码由文件头决定。相对路径基于进程工作目录。结果可保存其中的文件信息，或提取网格进入绑定流程。
     *
     * @param[in] path 待读文件的本机路径。
     * @param[in] limits 字节及记录数预算。
     * @return 完整 MSH 文档。
     * @throws std::runtime_error 文件无法打开，或读取与网格校验失败。
     * @see readMsh
     */
    MshDocument loadMsh(const std::filesystem::path& path, MshLimits limits = {});
    /*!
     * @brief 在内存中完成编码后，将文档保存到指定路径。
     *
     * @details
     * 编码通过后，以二进制截断模式打开目标。已有文件会被覆盖。编码失败时目标尚未打开，文件写入或关闭失败时可能留下部分内容。
     *
     * @param[in] path 目标文件的本机路径。
     * @param[in] document 网格及文件元数据。
     * @param[in] encoding 目标编码。
     * @param[in] version 目标版本。
     * @throws std::runtime_error 格式不相容、无法打开目标或写入失败。
     * @see writeMsh
     */
    void saveMsh(const std::filesystem::path& path, const MshDocument& document,
                 MshEncoding encoding = MshEncoding::Ascii, MshVersion version = MshVersion::V41);
    /*!
     * @brief 将已登记的 Gmsh 单元编号转换为中立描述。
     *
     * @param[in] code Gmsh 文件中的单元类型编号。
     * @return 包含单元族、维数、阶次、节点数及参考布局的值。
     * @throws std::runtime_error 编号未登记。
     */
    mesh::ElementType mshElementType(int code);
} // namespace emberfield::io
