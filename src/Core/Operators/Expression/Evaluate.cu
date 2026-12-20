/**
 * @file src/Core/Operators/Expression/Evaluate.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在设备默认流启动表达式批量求值。
 */
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Kernel/Expression/Batch.cuh>
#include <Core/Operators/Expression/Evaluate.cuh>
#include <algorithm>

namespace emberfield::operators::expression {
    void evaluateBatch(emberfield::expression::ProgramView program, const double* input,
                       emberfield::expression::Result* output, std::size_t count) {
        if (count == 0) {
            return;
        }
        constexpr unsigned threads = 128;
        const auto blocks = std::min<std::size_t>(1 + (count - 1) / threads, 65535);
        emberfield::expression::evaluateBatchKernel<<<static_cast<unsigned>(blocks), threads>>>(program, input, output,
                                                                                                count);
        device::check(cudaGetLastError());
        device::check(cudaStreamSynchronize(nullptr));
    }
} // namespace emberfield::operators::expression
