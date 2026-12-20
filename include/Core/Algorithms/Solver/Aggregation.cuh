/**
 * @file include/Core/Algorithms/Solver/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 执行代数多重网格的匹配与单点处理阶段。
 *
 * @details 算法在借入的图、映射和工作区之间组织同步互选、匹配及单点吸收设备操作。工作区及中间数组容量由层次准备者提供。
 */
/**
 * @namespace emberfield::algorithms::solver
 * @brief 组织基于强连接图的匹配及单点聚集。
 */

#pragma once

namespace emberfield::algorithms::solver {
    /*!
     * @brief 在强连接图上执行固定轮数的同步互选匹配。
     *
     * @details 每轮由两个设备操作组成。首先，每个未匹配点从仍未匹配的正权邻点中选择一项提议。
     * 优先选择更强的边。边权相同时比较由两端点生成的对称优先级，再比较邻点编号。
     * 随后只接受相互提议的端点对。所有提议先完成，已配对的端点从下一轮的候选中排除。
     * 设图有 N 个点、E 个存储邻接项，每轮至多读取 O(N+E) 项。
     *
     * @param[in] rows 图的点数。
     * @param[in] offsets 长度 rows+1 的设备 CSR 偏移。
     * @param[in] columns 与偏移对应的设备邻点索引。
     * @param[in] values 与列号同序的有限正边权。
     * @param[in] rounds 轮数，AMG 调用路径校验为 1 至 8。
     * @param[in,out] mates 长度 rows 的配对表。建新匹配时由调用方初始化为 -1。
     * @param[out] proposals 长度 rows 的设备暂存，保留末轮提议。
     * @pre 图对称且无自环。设备指针有效，所有可写区域彼此独立且与输入不重叠。
     * @note 两个操作在默认流上按序提交。本入口不读取设备完成状态，主机读取结果前须由调用方建立同步边界。
     *
     * @code{.cpp}
     * // mates 已在同一执行序列中置为 -1。
     * matching(rows, offsets, columns, values, 8, mates, proposals);
     * // 后续可在同一流中用 mates 构造聚合编号。
     * @endcode
     */
    void matching(int rows, const int* offsets, const int* columns, const double* values, int rounds, int* mates,
                  int* proposals);
    /*!
     * @brief 用两轮成员快照将单点吸收到有剩余容量的相邻聚合。
     *
     * @details 每轮先按旧映射及成员数生成提议。单点从大小为二或三的相邻聚合中选择最强连接，
     * 同权时选较小目标编号。下一份映射先复制旧值，目标按提议得分降序和细点编号升序接收，
     * 最多接收到四个成员。接收结束后交换本地指针，以新映射清零并重建大小和排序成员表。
     * 同一轮不会使用刚写入的映射生成新的提议。
     *
     * @par 写回位置与后续处理
     * 两份映射交替承载结果。固定两轮完成后，最终映射回到调用方原先传入的 map 缓冲。
     * sizes 和 memberSlots 与最终映射对应。空聚合编号由后续压缩步骤处理。
     *
     * @param[in] rows 细图点数。
     * @param[in] coarse 当前聚合编号范围的长度。
     * @param[in] offsets 长度 rows+1 的设备 CSR 偏移。
     * @param[in] columns 设备 CSR 邻点表。
     * @param[in] values 与邻点同序的有限正边权。
     * @param[in,out] map 长度 rows 的设备细点到聚合映射。
     * @param[out] nextMap 长度 rows 的设备映射暂存。
     * @param[in,out] sizes 长度 coarse+1 的设备聚合大小表。
     * @param[in,out] memberSlots 按每组四槽存储的设备成员表。
     * @param[out] proposals 长度 rows 的目标编号暂存。
     * @param[out] weights 长度 rows 的提议权重暂存。
     * @pre 图对称且无自环。映射、大小与成员表初始一致，聚合最多四点。当前设备可访问全部数组，可写区域不交叠。
     * @throws CudaError 设备内存复制或清零报告失败，此时中间数据可能已写入。
     * @note 最终成员操作提交后可由同一默认流上的后续阶段消费，主机访问须先同步。
     */
    void absorbSingletons(int rows, int coarse, const int* offsets, const int* columns, const double* values, int* map,
                          int* nextMap, int* sizes, int* memberSlots, int* proposals, double* weights);
} // namespace emberfield::algorithms::solver
