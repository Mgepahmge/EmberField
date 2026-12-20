/**
 * @file src/Frontend/IO/Result/Metadata.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将Backend提供的类型化身份转换为结果协议。
 *
 * @details 在文件协议和内存数据表示之间转换。
 */
#define PICOJSON_USE_INT64
#include <Backend/Case/Postprocess.cuh>
#include <Backend/Case/Region.cuh>
#include <Frontend/IO/Result/Metadata.cuh>
#include <algorithm>
#include <picojson.h>

namespace emberfield::io {
    ArchiveMetadata makeArchiveMetadata(const CaseDocument& document, const problem::AssembledThermalModel& model,
                                        const problem::ThermalPostprocessPlan& postprocess) {
        ArchiveMetadata result;
        result.document_ = document;
        const auto& prepared = *model.plan()->prepared();
        const auto& binding = prepared.bound()->data();
        static_cast<problem::CaseDefinition&>(result.document_) = binding.definition_;
        result.mesh_ = binding.mesh_;
        result.grid_ = postprocess.grid();
        result.monitors_ = postprocess.monitorLocations();
        result.dimension_ = prepared.space()->dimension();
        result.dofCount_ = prepared.space()->dofCount();
        result.nonzeros_ = model.spatial().nonZeroCount();
        const auto membership = problem::buildPhysicalMembership(
            *binding.mesh_, std::max<std::size_t>(1000000, result.grid_->cellCount() * 16));
        for (const auto& [key, members] : membership.members_) {
            PhysicalGroupMetadata group{key.first, key.second, {}};
            for (const auto& original : binding.mesh_->data().physicalGroups_) {
                if (original.key_.dimension_ == key.first && original.key_.tag_ == key.second) {
                    group.name_ = original.name_;
                }
            }
            result.physicalGroups_.push_back(std::move(group));
        }
        return result;
    }

    std::string serializeMonitorLocations(std::span<const problem::MonitorLocation> locations) {
        using J = picojson::value;
        using O = picojson::object;
        using A = picojson::array;
        A result;
        for (const auto& location : locations) {
            O entry{{"id", J(location.id_)}};
            if (const auto* node = std::get_if<problem::ResolvedNode>(&location.value_)) {
                entry["kind"] = J("node");
                entry["resolved"] = J(O{{"nodeTag", J(std::to_string(node->nodeTag_))},
                                        {"dofIndex", J(std::to_string(node->dofIndex_))}});
            }
            else if (const auto* point = std::get_if<problem::ResolvedPoint>(&location.value_)) {
                A bary, position;
                for (double value : point->barycentric_) {
                    bary.emplace_back(value);
                }
                for (double value : point->samplePositionM_) {
                    position.emplace_back(value);
                }
                entry["kind"] = J("point");
                entry["resolved"] = J(O{{"cellRow", J(std::to_string(point->cellRow_))},
                                        {"barycentric", J(bary)},
                                        {"samplePositionM", J(position)},
                                        {"effectiveToleranceM", J(point->effectiveToleranceM_)}});
            }
            else {
                const auto& region = std::get<problem::ResolvedRegion>(location.value_);
                entry["kind"] = J("region");
                entry["resolved"] =
                    J(O{{"cellCount", J(std::to_string(region.cellCount_))}, {"volumeM3", J(region.volumeM3_)}});
            }
            result.emplace_back(entry);
        }
        return J(result).serialize();
    }
} // namespace emberfield::io
