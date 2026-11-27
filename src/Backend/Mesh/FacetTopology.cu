/**
 * @file src/Backend/Mesh/FacetTopology.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理侧拓扑构建的排序工作区与结果存储。
 *
 * @details 将网格数据转换为后续有限元流程可使用的拓扑表示。
 */
#include <Backend/Mesh/FacetTopology.cuh>
#include <Core/Algorithms/Mesh/FacetTopology.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
namespace emberfield::mesh {
    FacetTopology buildFacetTopology(const Mesh& mesh, std::span<const CellRef> active, std::size_t maxFacets) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::mesh::buildFacetTopology", NvtxColor::SkyBlue);
        auto counts = algorithms::mesh::countFacets(mesh, active, maxFacets);
        std::vector<algorithms::mesh::FacetRecord> records(counts.visits_);
        std::vector<CellRef> cells(active.size());
        FacetTopology result;
        result.unsupported_.resize(counts.unsupported_);
        algorithms::mesh::enumerateFacets(mesh, active, records, result.unsupported_, cells);
        for (std::size_t begin = 0; begin < records.size();) {
            std::size_t end = begin + 1;
            while (end < records.size() && algorithms::mesh::sameFacet(records[begin], records[end])) {
                ++end;
            }
            Facet facet;
            const auto& first = records[begin];
            facet.nodes_.assign(first.nodes_.begin(), first.nodes_.begin() + first.size_);
            facet.uses_.reserve(end - begin);
            for (auto i = begin; i < end; ++i) {
                facet.uses_.push_back(records[i].use_);
            }
            result.facets_.push_back(std::move(facet));
            begin = end;
        }
        return result;
    }
} // namespace emberfield::mesh
