/**
 * @file src/Core/Operators/Sparse/StorageValidation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief CSR结构检查的启动策略。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#include <Core/Kernel/Sparse/StorageValidation.cuh>
#include <Core/Operators/Sparse/StorageValidation.cuh>
#include <algorithm>

namespace emberfield::operators::storage {
    void validate(std::size_t rows, std::size_t columns, std::size_t count, const void* offsets, const void* indices,
                  bool wide, int* bad) {
        const auto blocks = static_cast<unsigned>(std::max<std::size_t>(1, (rows + 255) / 256));
        if (wide) {
            kernels::storage::validate<<<blocks, 256>>>(rows, columns, count, static_cast<const std::int64_t*>(offsets),
                                                        static_cast<const std::int64_t*>(indices), bad);
        }
        else {
            kernels::storage::validate<<<blocks, 256>>>(rows, columns, count, static_cast<const std::int32_t*>(offsets),
                                                        static_cast<const std::int32_t*>(indices), bad);
        }
    }
} // namespace emberfield::operators::storage
