#include <Core/Algorithms/FEM/Scatter.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Assembly/Scatter.cuh>
#include <algorithm>
#include <numeric>

namespace emberfield::algorithms::fem {
    ScatterMapping groupScatterSlots(std::span<const std::int64_t> slots) {
        ScatterMapping result;
        auto& [targets, boundaries, order] = result;
        order.resize(slots.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        {
            EMBERFIELD_NVTX_SCOPE("emberfield::assembly::AssemblyAccumulator::add/sortSlots");
            std::stable_sort(order.begin(), order.end(),
                             [&](std::size_t a, std::size_t b) { return slots[a] < slots[b]; });
        }
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto slot = slots[order[i]];
            if (i == 0 || slot != targets.back()) {
                targets.push_back(slot);
                boundaries.push_back(i);
            }
        }
        boundaries.push_back(order.size());
        return result;
    }

    void scatter(std::size_t n, const std::int64_t* targets, const std::size_t* boundaries, const std::size_t* order,
                 const double* entries, double* output, double* next, int* status) {
        device::check(cudaMemset(status, 0, sizeof(int)));
        operators::assembly::reduce(n, targets, boundaries, order, entries, output, next, status);
        device::check(cudaGetLastError());
        int bad{};
        device::check(cudaMemcpy(&bad, status, sizeof(int), cudaMemcpyDeviceToHost));
        if (bad) {
            throw std::overflow_error("组装或线性系统出现不可表示的浮点结果");
        }
        operators::assembly::commit(n, targets, next, output);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }
} // namespace emberfield::algorithms::fem
