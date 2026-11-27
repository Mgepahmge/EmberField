/**
 * @file src/Core/Operators/Sparse/LocalBlock.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中启动配置，工作区及数值状态由调用者提供。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::local
 * @brief 提取和计算局部行块预条件数据。
 */

#include <Core/Kernel/Sparse/LocalBlock.cuh>
#include <Core/Operators/Sparse/LocalBlock.cuh>
#include <algorithm>
namespace emberfield::operators::local {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
    } // namespace
    using preconditioner::detail::BlockAction;
    template <linalg::Scalar T>
    void diagonalKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, T* inv, bool positive,
                        int* status) {
        if (n == 0) {
            return;
        }
        kernels::local::diagonalKernel<<<grid(n), 128>>>(n, rp, ci, av, wide, inv, positive, status);
    }

    template <linalg::Scalar T>
    void scaleKernel(std::size_t n, const T* inv, const T* rhs, T* out, int* status) {
        if (n == 0) {
            return;
        }
        kernels::local::scaleKernel<<<grid(n), 128>>>(n, inv, rhs, out, status);
    }

    template <linalg::Scalar T>
    void symmetryKernel(std::size_t n, const void* rp, const void* ci, const T* av, bool wide, int* status) {
        if (n == 0) {
            return;
        }
        kernels::local::symmetryKernel<<<grid(n), 128>>>(n, rp, ci, av, wide, status);
    }

    void countKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, bool wide,
                     std::size_t* counts) {
        if (q == 0) {
            return;
        }
        kernels::local::countKernel<<<grid(q), 128>>>(q, blocks, rp, ci, wide, counts);
    }

    template <linalg::Scalar T>
    void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const T* av, bool wide,
                    const std::size_t* localRp, std::size_t* localCi, T* localAv) {
        if (q == 0) {
            return;
        }
        kernels::local::fillKernel<<<grid(q), 128>>>(q, blocks, rp, ci, av, wide, localRp, localCi, localAv);
    }

    template <linalg::Scalar T>
    void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                      const std::size_t* ci, const T* av, T* factor, int* status) {
        if (q == 0) {
            return;
        }
        kernels::local::factorKernel<<<grid(q), 128>>>(q, blocks, fp, rp, ci, av, factor, status);
    }

    template <linalg::Scalar T>
    void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                     const T* av, const T* inv, const std::size_t* fp, const T* factor, BlockAction action, T omega,
                     int sweeps, const T* rhs, T* z, T* aux, int* status) {
        if (q == 0) {
            return;
        }
        kernels::local::solveKernel<<<grid(q), 128>>>(q, blocks, rp, ci, av, inv, fp, factor, action, omega, sweeps,
                                                      rhs, z, aux, status);
    }

    template void diagonalKernel(std::size_t n, const void* rp, const void* ci, const float* av, bool wide, float* inv,
                                 bool positive, int* status);

    template void diagonalKernel(std::size_t n, const void* rp, const void* ci, const double* av, bool wide,
                                 double* inv, bool positive, int* status);

    template void scaleKernel(std::size_t n, const float* inv, const float* rhs, float* out, int* status);

    template void scaleKernel(std::size_t n, const double* inv, const double* rhs, double* out, int* status);

    template void symmetryKernel(std::size_t n, const void* rp, const void* ci, const float* av, bool wide,
                                 int* status);

    template void symmetryKernel(std::size_t n, const void* rp, const void* ci, const double* av, bool wide,
                                 int* status);

    template void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const float* av,
                             bool wide, const std::size_t* localRp, std::size_t* localCi, float* localAv);

    template void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const double* av,
                             bool wide, const std::size_t* localRp, std::size_t* localCi, double* localAv);

    template void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                               const std::size_t* ci, const float* av, float* factor, int* status);

    template void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                               const std::size_t* ci, const double* av, double* factor, int* status);

    template void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                              const float* av, const float* inv, const std::size_t* fp, const float* factor,
                              BlockAction action, float omega, int sweeps, const float* rhs, float* z, float* aux,
                              int* status);

    template void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                              const double* av, const double* inv, const std::size_t* fp, const double* factor,
                              BlockAction action, double omega, int sweeps, const double* rhs, double* z, double* aux,
                              int* status);

} // namespace emberfield::operators::local
