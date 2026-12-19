/**
 * @file include/Core/Operators/Sparse/ChebyshevReduction.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 GPU 对角缩放绝对行和规约的内部模板。
 *
 * @details CUDA 源文件使用此模板装配 CUB 输入迭代器、规约工作区与标量回读路径。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/Kernel/Sparse/Chebyshev.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>

namespace emberfield::operators::sparse::detail {
    /*!
     * @brief 用惰性行和作为输入执行最大值规约。
     *
     * @details 计数迭代器产生行号，变换迭代器在 CUB 消费行号时计算对应行和。
     * 先查询 CUB 临时空间需求，再分配工作区并执行规约。设备输出的回读完成后返回，
     * 规约缓冲区由局部对象释放。每次准备遍历全部存储系数，避免分配逐行结果数组。
     *
     * @tparam T 矩阵与逆对角的实数精度。
     * @tparam Offset 有符号行偏移类型。
     * @param[in] rows 正的行数。
     * @param[in] offsets 长度为 rows + 1 的设备行偏移。
     * @param[in] values 由偏移索引的有限设备系数。
     * @param[in] inverse 长度为 rows 的设备正对角倒数。
     * @pre 当前设备与输入相同，外部写入已完成，数组有效至函数返回。
     * @return 最大缩放绝对行和，使用 double 表示。
     * @throws CudaError 分配、规约或回读失败，已取得的临时存储自动释放。
     */
    template <linalg::Scalar T, std::signed_integral Offset>
    double rowMaximum(int rows, const Offset* offsets, const T* values, const T* inverse) {
        using RowSum = kernels::sparse::ScaledAbsoluteRowSum<T, Offset>;
        using Index = cub::CountingInputIterator<int>;
        const cub::TransformInputIterator<double, RowSum, Index> input(Index(0), RowSum{offsets, values, inverse});
        CudaBuffer<double> output(1);
        std::size_t bytes = 0;
        execution::check(cub::DeviceReduce::Max(nullptr, bytes, input, output.deviceData(), rows),
                         "Chebyshev row maximum workspace");
        CudaBuffer<unsigned char> workspace(bytes);
        execution::check(cub::DeviceReduce::Max(workspace.deviceData(), bytes, input, output.deviceData(), rows),
                         "Chebyshev row maximum");
        double result{};
        output.copyToHost(std::span<double>(&result, 1));
        return result;
    }

    /*!
     * @brief 按偏移宽度分派规约。
     * @tparam T 矩阵与逆对角的实数精度。
     * @param[in] rows 正的矩阵行数。
     * @param[in] offsets 规范设备行偏移。
     * @param[in] wide 为 true 时使用 64 位有符号偏移，否则使用 32 位。
     * @param[in] values 设备系数。
     * @param[in] inverse 设备正对角倒数。
     * @return 规约所得的主机标量。
     * @note 设备、数组及异常契约沿用带类型的重载。
     */
    template <linalg::Scalar T>
    double rowMaximum(int rows, const void* offsets, bool wide, const T* values, const T* inverse) {
        return wide ? rowMaximum(rows, static_cast<const std::int64_t*>(offsets), values, inverse)
                    : rowMaximum(rows, static_cast<const int*>(offsets), values, inverse);
    }
} // namespace emberfield::operators::sparse::detail
