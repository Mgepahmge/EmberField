#include <Core/Kernel/Vector/Chebyshev.cuh>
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

    void launchChebyshevUpdate(int n, float alpha, float beta, const float* input, const float* inverse,
                               const float* product, float* direction, float* x, cudaStream_t stream) {
        kernels::vector::chebyshevUpdate<<<(static_cast<unsigned>(n) + 255) / 256, 256, 0, stream>>>(
            n, alpha, beta, input, inverse, product, direction, x);
        execution::check(cudaGetLastError(), "Chebyshev update");
        execution::check(cudaStreamSynchronize(stream), "Chebyshev synchronize");
    }

    void launchChebyshevUpdate(int n, double alpha, double beta, const double* input, const double* inverse,
                               const double* product, double* direction, double* x, cudaStream_t stream) {
        kernels::vector::chebyshevUpdate<<<(static_cast<unsigned>(n) + 255) / 256, 256, 0, stream>>>(
            n, alpha, beta, input, inverse, product, direction, x);
        execution::check(cudaGetLastError(), "Chebyshev update");
        execution::check(cudaStreamSynchronize(stream), "Chebyshev synchronize");
    }
} // namespace emberfield::operators::detail
