/**
 * @file src/Core/Operators/Sparse/ConvertLaunch.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装设备数值转换 kernel 的内部模板启动。
 *
 * @details 按源和目标类型实例化 kernel，将设备数组按既定索引表示写到输出存储。面向普通 C++ 的派发通过公共 Operator
 * 入口完成。
 */
#pragma once
#include <Core/Kernel/Sparse/Aggregation.cuh>
#include <Core/Operators/Sparse/Aggregation.cuh>

namespace emberfield::operators::aggregation::detail {
    template <BufferElement A, BufferElement B>
    void launchConvert(size_t n, const A* in, B* out, unsigned blocks) {
        if (n) {
            kernels::aggregation::convert<<<blocks, 256>>>(n, in, out);
        }
    }
} // namespace emberfield::operators::aggregation::detail
