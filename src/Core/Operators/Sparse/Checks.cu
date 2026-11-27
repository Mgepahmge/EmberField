/**
 * @file src/Core/Operators/Sparse/Checks.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中启动配置，工作区及数值状态由调用者提供。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::checks
 * @brief 检查 CSR 行内排序和系数的有限性。
 */

#include <Core/Kernel/Sparse/Checks.cuh>
#include <Core/Operators/Sparse/Checks.cuh>
#include <algorithm>
namespace emberfield::operators::checks {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
    } // namespace

    template <CsrIndex I>
    void ordered(std::size_t n, const I* rp, const I* ci, int* bad) {
        if (n == 0) {
            return;
        }
        kernels::checks::ordered<<<grid(n), 128>>>(n, rp, ci, bad);
    }

    template <linalg::Scalar T>
    void finiteKernel(std::size_t n, const T* x, int* bad) {
        if (n == 0) {
            return;
        }
        kernels::checks::finiteKernel<<<grid(n), 128>>>(n, x, bad);
    }

    template void ordered(std::size_t n, const std::int32_t* rp, const std::int32_t* ci, int* bad);

    template void ordered(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, int* bad);

    template void finiteKernel(std::size_t n, const float* x, int* bad);

    template void finiteKernel(std::size_t n, const double* x, int* bad);

} // namespace emberfield::operators::checks
