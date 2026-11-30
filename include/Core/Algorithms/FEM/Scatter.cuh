/**
 * @file include/Core/Algorithms/FEM/Scatter.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造按槽分组的映射并分阶段散布局部条目。
 *
 * @details 宿主端按目标稳定排序并记录分组边界。设备端先计算分组新值到临时区，检查有限性后才将有效批次提交到全局向量或
 * CSR 数值缓冲。
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace emberfield::algorithms::fem {
    /**
     * @struct emberfield::algorithms::fem::ScatterMapping
     * @brief 保存散布目标、分段边界及输入位置排列。
     *
     * @details
     * targets_ 按槽号排序和去重。第 i 段位于 [boundaries_[i], boundaries_[i+1])；段内用 order_
     * 找回原局部条目，便于按输入顺序按槽累积。
     *
     * 分段边界总比目标槽多一项，末项等于输入条目数。字段由结果对象持有，可以整体移动，也可以分别上传到设备映射缓存。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto mapping = groupScatterSlots(slots);
     * @endcode
     */
    struct ScatterMapping {
        std::vector<std::int64_t> targets_;
        std::vector<std::size_t> boundaries_;
        std::vector<std::size_t> order_;
    };

    /*!
     * @brief 按目标槽归并局部条目的散布映射。
     *
     * @details
     * 先构造原位置排列，再按槽号稳定排序。同一槽内的条目保留输入顺序，设备归约以该顺序累加，避免排序对浮点求和顺序引入额外变化。
     * 归约不需要在设备上重复对局部条目排序。
     *
     * 结果存有唯一目标、分段边界和来源排列。空槽表也具有唯一的末端边界 0。设输入数为 n，稳定排序是主要开销，返回存储为
     * O(n)。
     * @param[in] slots 按局部数值条目顺序排列的全局目标槽；重复槽表示多个贡献。
     * @return 拥有分组映射的 ScatterMapping，可上传并用于同一条目顺序的多个批次。
     *
     * @code{.cpp}
     * auto mapping = groupScatterSlots(slots);
     * @endcode
     */
    ScatterMapping groupScatterSlots(std::span<const std::int64_t> slots);
    /*!
     * @brief 在设备上验证并提交一批局部贡献。
     *
     * @details
     * 先清空状态标志，用映射按目标槽读取 entries 并把与原输出合并后的候选值写到
     * next。候选计算完成后同步读取状态；所有槽都可表示时才启动提交操作。
     *
     * 候选计算与最终提交使用同一流顺序。数值失败时尚未开始写 output；CUDA 提交失败时不保证所有输出槽都已更新。
     * @param[in] n 唯一目标槽的数量。
     * @param[in] targets 长度为 n 的设备目标槽数组。
     * @param[in] boundaries 长度为 n+1 的设备分段偏移。
     * @param[in] order 分组内到输入条目的设备排列。
     * @param[in] entries 只读的局部设备数值。
     * @param[in,out] output 读取旧值并写入更新值的全局数组。
     * @param[out] next 长度至少为 n 的候选设备数组。
     * @param[out] status 单个设备整数状态。
     * @pre 所有设备指针在当前设备可用。目标槽唯一，分组映射与 entries 同源。next 不与 output 或 entries 重叠。
     * @note 本函数无返回值。
     * @throws std::overflow_error 候选值出现不可表示的浮点结果。
     * @throws CudaError 启动、传输或同步失败。
     *
     * @code{.cpp}
     * scatter(n, targets, boundaries, order, entries, output, next, status);
     * @endcode
     */
    void scatter(std::size_t n, const std::int64_t* targets, const std::size_t* boundaries, const std::size_t* order,
                 const double* entries, double* output, double* next, int* status);
} // namespace emberfield::algorithms::fem
