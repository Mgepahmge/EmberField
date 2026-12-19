/**
 * @file src/Core/Operators/Sparse/Chebyshev.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 使用行索引和惰性变换输入执行 CUB 最大值规约。
 */
#include <Core/Operators/Sparse/Chebyshev.cuh>
#include <Core/Operators/Sparse/ChebyshevReduction.cuh>

namespace emberfield::operators::sparse {
    double scaledAbsoluteRowMaximum(int rows, const void* offsets, bool wide, const float* values,
                                    const float* inverse) {
        return detail::rowMaximum(rows, offsets, wide, values, inverse);
    }

    double scaledAbsoluteRowMaximum(int rows, const void* offsets, bool wide, const double* values,
                                    const double* inverse) {
        return detail::rowMaximum(rows, offsets, wide, values, inverse);
    }
} // namespace emberfield::operators::sparse
