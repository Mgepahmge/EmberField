/**
 * @file src/Backend/FEM/Assembly/Plan.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为符号组装算法准备并拥有结果及临时工作区。
 *
 * @details 向上层提供有限元计算入口，管理准备阶段产生的数据。
 */
#include <Backend/FEM/Assembly/Plan.cuh>
#include <Core/Algorithms/FEM/SymbolicAssembly.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace emberfield::assembly {
    std::shared_ptr<const AssemblyPlan> buildAssemblyPlan(std::size_t n, std::span<const DofList> stencils,
                                                          AssemblyLimits limits) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::assembly::buildAssemblyPlan", NvtxColor::Green);
        const auto counts = algorithms::fem::countAssembly(n, stencils, limits);
        std::size_t largest = 0;
        for (const auto& stencil : stencils) {
            largest = std::max(largest, stencil.size());
        }
        std::vector<std::uint64_t> scratch(largest);
        algorithms::fem::validateStencilUniqueness(stencils, scratch);
        std::vector<std::pair<Index, Index>> coordinates(n + counts.matrix_);
        const auto nnz = algorithms::fem::assemblyCoordinates(n, stencils, coordinates);
        if (nnz > limits.maxNonzeros_ || !std::in_range<Index>(nnz)) {
            throw std::length_error("规范CSR非零数超限");
        }
        coordinates.resize(nnz);
        auto p = std::shared_ptr<AssemblyPlan>(new AssemblyPlan);
        p->stencils_.assign(stencils.begin(), stencils.end());
        p->offsets_.resize(n + 1);
        p->columns_.resize(nnz);
        p->matrixSlots_.resize(counts.matrix_);
        p->matrixOffsets_.resize(stencils.size() + 1);
        p->vectorOffsets_.resize(stencils.size() + 1);
        p->components_.resize(n);
        std::vector<std::size_t> parent(n), labels(n);
        p->componentCount_ =
            algorithms::fem::fillAssembly(n, stencils, coordinates,
                                          {p->offsets_, p->columns_, p->matrixSlots_, p->matrixOffsets_,
                                           p->vectorOffsets_, p->components_, parent, labels});
        return p;
    }
} // namespace emberfield::assembly
