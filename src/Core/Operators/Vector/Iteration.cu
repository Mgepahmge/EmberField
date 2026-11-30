#include <Core/Kernel/Vector/Jacobi.cuh>
#include <Core/Operators/Vector/Iteration.cuh>

namespace emberfield::operators::detail {
    void launchJacobi(int n, float weight, const float* inverse, const float* rhs, const float* product, float* x,
                      cudaStream_t stream) {
        kernels::vector::update<<<(static_cast<unsigned>(n) + 255) / 256, 256, 0, stream>>>(n, weight, inverse, rhs,
                                                                                            product, x);
        execution::check(cudaGetLastError(), "Jacobi update");
        execution::check(cudaStreamSynchronize(stream), "Jacobi synchronize");
    }

    void launchJacobi(int n, double weight, const double* inverse, const double* rhs, const double* product, double* x,
                      cudaStream_t stream) {
        kernels::vector::update<<<(static_cast<unsigned>(n) + 255) / 256, 256, 0, stream>>>(n, weight, inverse, rhs,
                                                                                            product, x);
        execution::check(cudaGetLastError(), "Jacobi update");
        execution::check(cudaStreamSynchronize(stream), "Jacobi synchronize");
    }

} // namespace emberfield::operators::detail
