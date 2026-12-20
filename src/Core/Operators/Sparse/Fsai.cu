/**
 * @file src/Core/Operators/Sparse/Fsai.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 配置并提交 FSAI 的设备构造。
 */
#include <Core/Kernel/Sparse/Fsai.cuh>
#include <Core/Operators/Sparse/Fsai.cuh>
#include <algorithm>

namespace emberfield::operators::fsai {
    static_assert(maxRowEntries == kernels::fsai::maxWidth);

    namespace {
        unsigned grid(int rows, unsigned rowsPerBlock) {
            return std::min((static_cast<unsigned>(rows) + rowsPerBlock - 1) / rowsPerBlock, 65535u);
        }
    } // namespace

    void count(int rows, int width, const void* offsets, const void* columns, const float* values, bool wide,
               int* counts) {
        kernels::fsai::countPattern<<<grid(rows, 128), 128>>>(rows, width, offsets, columns, values, wide, counts);
        execution::check(cudaGetLastError(), "FSAI pattern count");
    }

    void build(int rows, const void* offsets, const void* columns, const float* values, const float* inverse, bool wide,
               const int* factorOffsets, int* factorColumns, float* factorValues, int* status) {
        constexpr auto warps = kernels::fsai::warpsPerBlock;
        kernels::fsai::buildFactor<<<grid(rows, warps), warps * 32>>>(
            rows, offsets, columns, values, inverse, wide, factorOffsets, factorColumns, factorValues, status);
        execution::check(cudaGetLastError(), "FSAI factor construction");
    }

    void count(int rows, int width, const void* offsets, const void* columns, const double* values, bool wide,
               int* counts) {
        kernels::fsai::countPattern<<<grid(rows, 128), 128>>>(rows, width, offsets, columns, values, wide, counts);
        execution::check(cudaGetLastError(), "FSAI pattern count");
    }

    void build(int rows, const void* offsets, const void* columns, const double* values, const double* inverse,
               bool wide, const int* factorOffsets, int* factorColumns, double* factorValues, int* status) {
        constexpr auto warps = kernels::fsai::warpsPerBlock;
        kernels::fsai::buildFactor<<<grid(rows, warps), warps * 32>>>(
            rows, offsets, columns, values, inverse, wide, factorOffsets, factorColumns, factorValues, status);
        execution::check(cudaGetLastError(), "FSAI factor construction");
    }
} // namespace emberfield::operators::fsai
