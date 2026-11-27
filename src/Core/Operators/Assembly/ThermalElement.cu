/** @file ThermalElement.cu @brief 集中管理计算核启动方式，不拥有缓冲区。 */
#include <Core/Kernel/Assembly/ThermalElement.cuh>
#include <Core/Operators/Assembly/ThermalElement.cuh>
#include <algorithm>
namespace emberfield::operators::element {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
    } // namespace
    using namespace thermal;
    void elementKernel(std::size_t count, unsigned n, unsigned qCount, unsigned d, int op, const double* weights,
                       const double* values, const double* gradients, const double* coefficient, const double* ambient,
                       const double* scales, double* matrices, double* loads, int* errors) {
        if (count == 0) {
            return;
        }
        kernels::element::elementKernel<<<grid(count), 128>>>(count, n, qCount, d, op, weights, values, gradients,
                                                              coefficient, ambient, scales, matrices, loads, errors);
    }

    void addKernel(std::size_t count, unsigned n, const double* a, const double* b, double* out, int* errors) {
        if (count == 0) {
            return;
        }
        kernels::element::addKernel<<<grid(count), 128>>>(count, n, a, b, out, errors);
    }

} // namespace emberfield::operators::element
