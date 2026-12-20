/**
 * @file src/Core/Operators/Sparse/System.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中启动配置，工作区及数值状态由调用者提供。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::system
 * @brief 计算离散热系统及约束消元所需的数据。
 */

#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/Kernel/Sparse/System.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <algorithm>

namespace emberfield::operators::system {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>((n + 127) / 128, 65535)); }
    } // namespace

    void project(std::size_t count, const std::uint64_t* ids, const double* g, double* x) {
        if (count == 0) {
            return;
        }
        kernels::system::project<<<grid(count), 128>>>(count, ids, g, x);
    }

    void temperature(std::size_t n, const double* x, std::size_t count, const std::uint64_t* dofs, const double* values,
                     int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::temperature<<<grid(n), 128>>>(n, x, count, dofs, values, flag);
    }

    void canonical(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* v, int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::canonical<<<grid(n), 128>>>(n, rp, ci, v, flag);
    }

    void finiteVector(std::size_t n, const double* x, int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::finiteVector<<<grid(n), 128>>>(n, x, flag);
    }

    void equalPattern(std::size_t n, const std::int64_t* a, const std::int64_t* b, int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::equalPattern<<<grid(n), 128>>>(n, a, b, flag);
    }

    void combine(std::size_t n, const double* spatial, double* mass, double dt, double* out, int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::combine<<<grid(n), 128>>>(n, spatial, mass, dt, out, flag);
    }

    void addLoad(std::size_t n, const double* load, double* rhs, int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::addLoad<<<grid(n), 128>>>(n, load, rhs, flag);
    }

    void eliminate(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* old,
                   const double* oldRhs, const unsigned char* mask, const double* g, double* out, double* rhs,
                   int* flag) {
        if (n == 0) {
            return;
        }
        kernels::system::eliminate<<<grid(n), 128>>>(n, rp, ci, old, oldRhs, mask, g, out, rhs, flag);
    }

    void combineSpatial(std::size_t n, const double* conductivity, const double* convection, double* spatial,
                        int* flag) {
        if (n) {
            kernels::system::combineSpatial<<<grid(n), 128>>>(n, conductivity, convection, spatial, flag);
        }
    }

    void candidateResidual(std::size_t n, const double* temperature, const double* load, const double* storage,
                           double timeStep, const unsigned char* constrained, const double* prescribed, double* full,
                           double* free, int* flag) {
        if (n) {
            kernels::system::candidateResidual<<<grid(n), 128>>>(n, temperature, load, storage, timeStep, constrained,
                                                                 prescribed, full, free, flag);
        }
    }

    bool relaxTemperature(std::size_t n, const double* linear, const unsigned char* constrained, double omega,
                          double* current, CudaBuffer<int>& changed) {
        if (!n) {
            return false;
        }
        device::check(cudaMemset(changed.deviceData(), 0, sizeof(int)));
        kernels::system::relaxTemperature<<<grid(n), 128>>>(n, linear, constrained, omega, current,
                                                            changed.deviceData());
        device::check(cudaGetLastError());
        int value = 0;
        changed.copyToHost(std::span<int>(&value, 1));
        return value != 0;
    }
} // namespace emberfield::operators::system
