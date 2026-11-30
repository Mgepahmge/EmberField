/**
 * @file include/Frontend/IO/Result/Metadata.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 读写结果归档的元数据信息。
 *
 * @details 接口描述归档和时间步元数据所需的值，连接版本、物理字段和结果文件索引。计算结果保持为内存对象直到 Frontend
 * 编码。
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
     * @brief 物理组字典条目。
     * @code
     * PhysicalGroupMetadata group{2,11,"plate"};
     * @endcode
     */
    struct PhysicalGroupMetadata {
        int dimension_; //!< 监测实体的拓扑维数。
        std::int64_t tag_; //!< 原始物理组的标签。
        std::optional<std::string> name_; //!< 维数、标签和可选名称。
    };
    /**
     * @struct emberfield::io::ArchiveMetadata
     * @brief 输出摘要需要的值及共享不可变网格，不拥有计算计划。
     * @code
     * auto metadata=makeArchiveMetadata(document,model,postprocess);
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
     * @brief 从计算结果提取发布数据，随后可以销毁计算计划。
     * @param[in] document 来源及发布选项。
     * @param[in] model 同源模型。
     * @param[in] postprocess 同源后处理计划。
     * @pre 三者同源。
     * @return 拥有元数据和网格共享所有权。
     * @code
     * auto metadata=makeArchiveMetadata(doc,model,plan);
     * @endcode
     */
    ArchiveMetadata makeArchiveMetadata(const CaseDocument& document, const problem::AssembledThermalModel& model,
                                        const problem::ThermalPostprocessPlan& postprocess);
    /*!
     * @brief 编码监测定位字典。
     * @param[in] locations 类型化定位。
     * @pre 位置完整有效。
     * @return JSON数组UTF-8文本。
     * @code
     * auto json=serializeMonitorLocations(plan.monitorLocations());
     * @endcode
     */
    std::string serializeMonitorLocations(std::span<const problem::MonitorLocation> locations);
} // namespace emberfield::io
