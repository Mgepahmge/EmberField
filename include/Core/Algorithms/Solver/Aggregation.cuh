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
     * @brief 同步互选匹配的固定轮数递推。
     * @param[in] rows 图阶数。
     * @param[in] offsets CSR偏移。
     * @param[in] columns 列号。
     * @param[in] values 正边权。
     * @param[in] rounds 轮数1..8。
     * @param[in] mates 已初始化为-1的可写配对。
     * @param[in] proposals rows长scratch。
     * @pre 对称正权无自环图，当前设备及数组有效，不与CSR交叠。
     * @note 无；库失败抛异常。
     * @code
     * matching(n,rp,ci,a,8,mates,proposals);
     * @endcode
     */
    void matching(int rows, const int* offsets, const int* columns, const double* values, int rounds, int* mates,
                  int* proposals);
    /*!
     * @brief 使用两轮完整快照吸收单点；输出最终map和成员表。
     * @param[in] rows 图阶数。
     * @param[in] coarse 聚合数。
     * @param[in] offsets CSR偏移。
     * @param[in] columns 列号。
     * @param[in] values 权重。
     * @param[in] map rows长可写映射。
     * @param[in] nextMap rows长scratch。
     * @param[in] sizes coarse+1长可写大小。
     * @param[in] memberSlots coarse*4长可写成员表。
     * @param[in] proposals rows长提议scratch。
     * @param[in] weights rows长提议权重scratch。
     * @pre 初始成员表有效，聚合最多4点，各可写数组互不交叠且当前设备有效。
     * @note 无；失败后候选scratch可能部分修改，调用方丢弃未完成构建。
     * @code
     * absorbSingletons(n,nc,rp,ci,a,map,next,sizes,members,p,w);
     * @endcode
     */
    void absorbSingletons(int rows, int coarse, const int* offsets, const int* columns, const double* values, int* map,
                          int* nextMap, int* sizes, int* memberSlots, int* proposals, double* weights);
} // namespace emberfield::algorithms::solver
