/**
 * @file include/Frontend/IO/Result/Metadata.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从计算上下文提取发布元数据，并编码监测定位字典。
 *
 * @details
 * 元数据组合有效算例、共享网格、离散规模和监测位置。归档用这些数据构建摘要及字典。
 */
#pragma once
#include <Core/DataStructure/Case/Results.cuh>
#include <Frontend/IO/Case/Document.cuh>

namespace emberfield::problem {
    class AssembledThermalModel;
    class ThermalPostprocessPlan;
} // namespace emberfield::problem

namespace emberfield::io {
    /**
     * @struct emberfield::io::PhysicalGroupMetadata
     * @brief 记录以维数和原始标签标识的物理组及可选名称。
     */
    struct PhysicalGroupMetadata {
        int dimension_; //!< 监测实体的拓扑维数。
        std::int64_t tag_; //!< 原始物理组的标签。
        std::optional<std::string> name_; //!< 维数、标签和可选名称。
    };

    /**
     * @struct emberfield::io::ArchiveMetadata
     * @brief 按值保存归档设置、定位字典和离散规模，并共享网格的只读所有权。
     *
     * @details
     * document_ 保留前端路径及发布设置，其物理定义取自实际绑定的快照。mesh_ 用于来源规模和物理组字典，grid_
     * 用于活动点和单元统计。nonzeros_ 记录空间算子的结构非零项数。保存此结构后可释放组装模型与后处理计划。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::io::ArchiveMetadata describeRun(
     *     const emberfield::io::CaseDocument& document,
     *     const emberfield::problem::AssembledThermalModel& model,
     *     const emberfield::problem::ThermalPostprocessPlan& postprocess) {
     *     auto metadata = emberfield::io::makeArchiveMetadata(document, model, postprocess);
     *     return metadata;
     * }
     * @endcode
     */
    struct ArchiveMetadata {
        CaseDocument document_; //!< 有效物理及来源/发布选项。
        std::shared_ptr<const mesh::Mesh> mesh_; //!< 原始不可变网格身份。
        std::shared_ptr<const field::VisualizationGrid> grid_; //!< 已准备的可视化网格。
        std::vector<problem::MonitorLocation> monitors_; //!< 类型化监测定位。
        std::vector<PhysicalGroupMetadata> physicalGroups_; //!< 已出现物理组。
        unsigned dimension_{}; //!< 物理维数。
        std::size_t dofCount_{}, //!< 已组装的自由度数。
            nonzeros_{}; //!< 已组装矩阵的结构非零元数。
    };

    /*!
     * @brief 从同源计算对象提取归档所需的独立元数据。
     *
     * @details
     * 复制输入文档，再用模型中的绑定定义替换其物理基类，保留文件配置。共享原网格和后处理网格，复制监测位置，记录空间维数、全局自由度数与空间矩阵结构非零项数。物理组取原网格的成员索引，按维数与标签登记，并从原声明查找名称。
     *
     * @param[in] document 提供与本次计算对应的网格路径及发布选项。
     * @param[in] model 已组装且仍有效的热模型。
     * @param[in] postprocess 为同一准备上下文建立的后处理计划。
     * @pre 调用方保证三者来源一致。
     * @return 可独立于计算计划保留的归档元数据。
     * @throws std::length_error 物理组索引超过构建预算。
     */
    ArchiveMetadata makeArchiveMetadata(const CaseDocument& document, const problem::AssembledThermalModel& model,
                                        const problem::ThermalPostprocessPlan& postprocess);
    /*!
     * @brief 将已定位的监测信息转换为 JSON 字典数组。
     *
     * @details
     * 按输入顺序输出 id、kind 和
     * resolved。节点项写入网格节点标签及自由度号，点项写入活动行、重心坐标、米制采样位置和容差，区域项写入单元数和立方米体积。标签、下标和计数使用十进制字符串，便于精确保留整数。空输入生成空数组。
     *
     * @param[in] locations 由后处理计划解析的监测位置。
     * @return 拥有 JSON 字节的字符串。
     */
    std::string serializeMonitorLocations(std::span<const problem::MonitorLocation> locations);
} // namespace emberfield::io
