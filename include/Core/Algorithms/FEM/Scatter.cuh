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
     * @brief 持有按目标槽排序的散布分段及其来源索引。
     *
     * @details 对 m 个局部条目和 g 个不同目标，targets_ 有 g 项，order_ 有 m 项，
     * boundaries_ 有 g+1 项。第 i 段通过 boundaries_[i] 和 boundaries_[i+1] 截取 order_，
     * 其中每个索引均指向原输入位置。相同目标内的来源保持输入顺序。
     * 例如槽序列 [4,2,4] 对应 targets_=[2,4]、boundaries_=[0,1,3] 和 order_=[1,0,2]。
     * 因此槽 4 从局部位置 0 和 2 依次取值。空输入仍保留边界 [0]。
     *
     * @par 使用示例
     * slots 按局部数值顺序排列。映射可以在数值变化而槽序保持一致的批次间复用。
     * @code{.cpp}
     * const auto mapping = groupScatterSlots(slots);
     * const auto groupCount = mapping.targets_.size();
     * // 上传三个数组后，将 groupCount 与对应的设备指针传给 scatter。
     * @endcode
     * @see emberfield::algorithms::fem::scatter
     */
    struct ScatterMapping {
        std::vector<std::int64_t> targets_; //!< 升序唯一目标槽。
        std::vector<std::size_t> boundaries_; //!< 每段起点及末端哨兵。
        std::vector<std::size_t> order_; //!< 每个分组位置对应的原始条目下标。
    };

    /*!
     * @brief 将局部条目按目标槽分组，并保持同槽条目的原始相对顺序。
     *
     * @details 建立从零开始的来源索引排列，按索引对应的目标槽稳定排序。
     * 扫描排序结果，在首次遇到每个槽时登记槽号及段起点。最后追加总条目数作为哨兵。
     * 数值数组无需伴随排序。该映射可用于装配同结构的多批数值。
     * 对 m 个输入，结果占 O(m) 空间，主要开销为索引稳定排序。
     *
     * @param[in] slots 原输入次序下的目标槽，重复槽表示多项贡献。
     * @return 独立拥有的分组映射，长度和索引约定见 ScatterMapping。
     * @throws std::bad_alloc 映射数组分配失败。
     * @note 此阶段按槽值分组。设备散布前由调用方保证槽索引有效。
     */
    ScatterMapping groupScatterSlots(std::span<const std::int64_t> slots);
    /*!
     * @brief 将局部贡献按槽累加，并在整批数值通过检查后写回全局数组。
     *
     * @details 在当前设备清空状态字。对每个唯一目标槽，从 output 中该槽的旧值开始，
     * 按映射依次读取并累加局部条目。归约输出写入 next，每个输入值及每次加法结果都须有限。
     * 设备标志回传主机后，任何数值失败都使整批停在提交之前。全部通过后才启动写回，
     * 将各候选值复制到对应目标槽，其余槽保留原值。
     *
     * @par 设备与同步
     * 映射、局部数值、全局数组和暂存均来自调用方。归约与提交按默认流顺序执行，
     * 主机同步读取数值状态，并在提交后等待默认流完成。对 m 个局部条目与 n 个唯一目标，
     * 归约及写回遍历 O(m+n) 个位置，设备候选区需 n 项及一个状态字。
     * CUDA 执行或同步异常时，若已经开始提交，部分槽可能已更新。
     *
     * @param[in] n 唯一目标数。
     * @param[in] targets 长度为 n 的设备槽数组，各值为 output 内互异的有效索引。
     * @param[in] boundaries 长度为 n+1 的设备分段偏移，从零开始并以局部条目数结尾。
     * @param[in] order 与局部条目数等长的设备来源索引。
     * @param[in] entries 与映射同序的设备局部数值数组。
     * @param[in,out] output 读取目标旧值并接收已验证候选的全局设备数组。
     * @param[out] next 长度至少为 n 的设备候选缓冲。
     * @param[out] status 可写的单个设备 int 状态字。
     * @pre 指针在当前设备有效。可写暂存互相独立，也不覆盖映射或输入数据。
     * @throws std::overflow_error 局部数值或累加中间结果非有限，此时 output 尚未提交。
     * @throws CudaError 设备启动、传输或同步失败。
     * @see emberfield::algorithms::fem::groupScatterSlots
     *
     * @par 使用示例
     * 下面的设备映射对应槽序列 [4,2,4]。若 entries 是 [1,2,3]，槽 2 和槽 4 原值均为 10，
     * 则写回 12 和 14。调用方保留缓冲区，可对同一映射继续更新全局数组。
     * @code{.cpp}
     * // 所有指针均指向当前设备中的已分配数组。
     * scatter(2, deviceTargets, deviceBoundaries, deviceOrder, entries, output, next, status);
     * // 返回后可读取本批结果，或者在同一输出上累加下一批。
     * @endcode
     */
    void scatter(std::size_t n, const std::int64_t* targets, const std::size_t* boundaries, const std::size_t* order,
                 const double* entries, double* output, double* next, int* status);
} // namespace emberfield::algorithms::fem
