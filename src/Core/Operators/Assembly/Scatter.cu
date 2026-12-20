/**
 * @file src/Core/Operators/Assembly/Scatter.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中启动配置，工作区及数值状态由调用者提供。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::assembly
 * @brief 执行有限元局部数据向全局稀疏结构的散射。
 */

#include <Core/Kernel/Assembly/Scatter.cuh>
#include <Core/Operators/Assembly/Scatter.cuh>
#include <algorithm>

namespace emberfield::operators::assembly {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
    } // namespace

    using Index = std::int64_t;

    void reduce(std::size_t n, const Index* targets, const std::size_t* offsets, const std::size_t* sources,
                const double* input, const double* old, double* next, int* error) {
        if (n == 0) {
            return;
        }
        kernels::assembly::reduce<<<grid(n), 128>>>(n, targets, offsets, sources, input, old, next, error);
    }

    void commit(std::size_t n, const Index* targets, const double* next, double* output) {
        if (n == 0) {
            return;
        }
        kernels::assembly::commit<<<grid(n), 128>>>(n, targets, next, output);
    }

} // namespace emberfield::operators::assembly
