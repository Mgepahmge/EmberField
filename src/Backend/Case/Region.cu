/**
 * @file src/Backend/Case/Region.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现块覆盖优先的物理分组与确定性的选择器集合运算。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/Region.cuh>
#include <Backend/Case/Validation.cuh>
#include <Core/Algorithms/Mesh/Region.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>

namespace emberfield::problem {
    PhysicalMembership buildPhysicalMembership(const mesh::Mesh& mesh, std::size_t maxEntries) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::buildPhysicalMembership", emberfield::NvtxColor::Yellow);
        return algorithms::mesh::indexPhysicalGroups(mesh, maxEntries);
    }

    RegionResult resolveRegion(const RegionSelector& selector, const PhysicalMembership& index, CaseLimits limits) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::resolveRegion", emberfield::NvtxColor::Yellow);
        validateLimits(limits);
        Diagnostics diagnostics(limits.maxDiagnostics_);
        auto cells = algorithms::mesh::selectRegion(selector, index, limits, diagnostics);
        if (!diagnostics.hasErrors() && cells.empty()) {
            diagnostics.add(
                {Severity::Error, "EMPTY_SELECTION", "", {}, {}, "最终区域选择为空", "检查分组身份、维数和集合表达式"});
        }
        return {std::move(cells), std::move(diagnostics)};
    }
} // namespace emberfield::problem
