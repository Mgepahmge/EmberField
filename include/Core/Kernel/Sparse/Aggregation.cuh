/**
 * @file include/Core/Kernel/Sparse/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 设备计算实现。
 *
 * @details 设备函数由对应 Operator 配置并启动，调用方按接口准备设备存储。
 */

/**
 * @namespace emberfield::kernels::aggregation
 * @brief 执行稀疏强连接、聚集和层间转移。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::kernels::aggregation {
    using Key = unsigned long long;
    /*!
     * @brief 将行列拼为键。
     * @param[in] r 行。
     * @param[in] c 列。
     * @pre 非负。
     * @return 键。
     * @code
     * key(1,2);
     * @endcode
     */
    __device__ Key key(int r, int c) { return (Key(unsigned(r)) << 32) | unsigned(c); }

    /*!
     * @brief 压缩坐标键。

     * @param[in] r 行。

     * @param[in] c 列。

     * @param[in] bits 列位宽。
     * @pre 位宽可容纳列。

     * @return 键。

     * @code
     * sortKey(1,2,8);
     * @endcode
     */
    __device__ Key sortKey(int r, int c, int bits) { return (Key(unsigned(r)) << bits) | unsigned(c); }

    /*!
     * @brief 对称边哈希，用于匹配强度相同时的确定性选择。
     * @param[in] i 端点。

     * @param[in] j 端点。

     * @pre 非负。

     * @return 优先级。

     * @code
     * edgePriority(1,2);
     * @endcode
     */
    __device__ Key edgePriority(int i, int j) {
        Key h = key(min(i, j), max(i, j));
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }

    /*!
     * @brief 逐条映射矩阵坐标，为规范化或直接 Galerkin 生成键值数组。
     * @param[in] n 本阶段维度或条目数。
     * @param[in] rowOffsets 当前设备上的rowOffsets数组或参数。
     * @param[in] columnIndices 当前设备上的columnIndices数组或参数。
     * @param[in] entries 当前设备上的entries数组或参数。
     * @param[in] map 当前设备上的map数组或参数。
     * @param[in] keys 当前设备上的keys数组或参数。
     * @param[in] values 当前设备上的values数组或参数。
     * @param[in] bits 当前设备上的bits数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @code
     * mapEntries<<<blocks,256>>>(n,rowOffsets,columnIndices,entries,map,keys,values,bits);
     * @endcode
     */
    __global__ void mapEntries(int n, const int* rowOffsets, const int* columnIndices, const double* entries,
                               const int* map, Key* keys, double* values, int bits) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
            keys[j] = sortKey(map ? map[i] : i, map ? map[columnIndices[j]] : columnIndices[j], bits);
            values[j] = entries[j];
        }
    }

    /*!
     * @brief 解包唯一坐标并统计每行条目数。
     * @param[in] nnz 输入条目数。
     * @param[in] keys 排序坐标键。
     * @param[in] v 归并后的数值。
     * @param[in] counts 行条目计数。
     * @param[in] columnIndices CSR 列索引。
     * @param[in] entries CSR 系数。
     * @param[in] bits 键的列位宽。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 行计数供后续排他扫描生成 CSR 偏移，不改变已排序条目顺序。
     * @code
     * unpack(nnz,keys,v,counts,columnIndices,entries,bits);
     * @endcode
     */
    __global__ void unpack(int nnz, const Key* keys, const double* v, int* counts, int* columnIndices, double* entries,
                           int bits) {
        int j = blockIdx.x * blockDim.x + threadIdx.x;
        if (j >= nnz) {
            return;
        }
        atomicAdd(counts + int(keys[j] >> bits), 1);
        columnIndices[j] = int(keys[j] & ((Key(1) << bits) - 1));
        entries[j] = v[j];
    }

    /*!
     * @brief 校验本层数值与对角倒数，同时计算行最大非对角强度。
     * @param[in] n 本阶段工作维度。
     * @param[in] rowOffsets CSR 行偏移。
     * @param[in] columnIndices CSR 列索引。
     * @param[in] a 输入矩阵或系数。
     * @param[in] bad 错误标志。
     * @param[in] maximum 行最大非对角强度。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 每行独立扫描，错误通过整数标志归并；最大强度缓存在 setup 工作区。
     * @code
     * validate(n,rowOffsets,columnIndices,a,bad,maximum);
     * @endcode
     */
    __global__ void validate(int n, const int* rowOffsets, const int* columnIndices, const double* a, int* bad,
                             double* maximum) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        double diag = 0, mx = 0;
        for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
            if (!isfinite(a[j])) {
                atomicExch(bad, 1);
            }
            if (columnIndices[j] == i) {
                diag = a[j];
            }
            else {
                mx = fmax(mx, fabs(a[j]));
            }
        }
        if (diag == 0 || !isfinite(diag) || !isfinite(1.0 / diag)) {
            atomicExch(bad, 1);
        }
        if (maximum) {
            maximum[i] = mx;
        }
    }

    /*!
     * @brief 检查 CSR 边界、索引、有限值及列有序唯一性。
     * @param[in] n 本阶段工作维度。
     * @param[in] nnz 输入条目数。
     * @param[in] rowOffsets CSR 行偏移。
     * @param[in] columnIndices CSR 列索引。
     * @param[in] entries CSR 系数。
     * @param[in] flags 扫描或校验标志。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 标志位 1 表示需要排序归并，位 2 表示非法结构或非有限系数。
     * @code
     * checkCanonical(n,nnz,rowOffsets,columnIndices,entries,flags);
     * @endcode
     */
    __global__ void checkCanonical(int n, int nnz, const int* rowOffsets, const int* columnIndices,
                                   const double* entries, int* flags) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        if (rowOffsets[0] != 0 || rowOffsets[n] != nnz || rowOffsets[i] < 0 || rowOffsets[i] > rowOffsets[i + 1] ||
            rowOffsets[i + 1] > nnz) {
            atomicOr(flags, 2);
            return;
        }
        int previous = -1;
        for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
            if (columnIndices[j] < 0 || columnIndices[j] >= n || !isfinite(entries[j])) {
                atomicOr(flags, 2);
            }
            if (columnIndices[j] <= previous) {
                atomicOr(flags, 1);
            }
            previous = columnIndices[j];
        }
    }

    /*!
     * @brief 计数或填充双向强边；空键指针表示计数，否则使用扫描后的行写入偏移。
     * @param[in] n 本阶段维度或条目数。
     * @param[in] rowOffsets 当前设备上的rowOffsets数组或参数。
     * @param[in] columnIndices 当前设备上的columnIndices数组或参数。
     * @param[in] entries 当前设备上的entries数组或参数。
     * @param[in] maximum 当前设备上的maximum数组或参数。
     * @param[in] threshold 当前设备上的threshold数组或参数。
     * @param[in] keys 当前设备上的keys数组或参数。
     * @param[in] weights 当前设备上的weights数组或参数。
     * @param[in] count 当前设备上的count数组或参数。
     * @param[in] bits 当前设备上的bits数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @code
     * strength<<<blocks,256>>>(n,rowOffsets,columnIndices,entries,maximum,threshold,keys,weights,count,bits);
     * @endcode
     */
    __global__ void strength(int n, const int* rowOffsets, const int* columnIndices, const double* entries,
                             const double* maximum, double threshold, Key* keys, double* weights, int* count,
                             int bits) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int pos = keys ? count[i] : 0;
        for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
            int c = columnIndices[j];
            double weight = (i != c && maximum[i] > 0 && fabs(entries[j]) / maximum[i] >= threshold)
                ? fabs(entries[j]) / maximum[i]
                : 0;
            if (weight > 0) {
                if (keys) {
                    keys[pos] = sortKey(i, c, bits);
                    keys[pos + 1] = sortKey(c, i, bits);
                    weights[pos] = weights[pos + 1] = weight;
                }
                pos += 2;
            }
        }
        if (!keys) {
            count[i] = pos;
        }
    }

    /*!
     * @brief 基于固定匹配快照为每个未匹配点选择最优邻居。
     * @param[in] n 本阶段工作维度。
     * @param[in] rowOffsets CSR 行偏移。
     * @param[in] columnIndices CSR 列索引。
     * @param[in] weights 强度或排序候选权重。
     * @param[in] mate 当前配对端点。
     * @param[in] proposal 每个细点的提议。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 按权重、对称边哈希降序、邻点编号升序决定唯一提议；不在本内核更新匹配。
     * @code
     * propose(n,rowOffsets,columnIndices,weights,mate,proposal);
     * @endcode
     */
    __global__ void propose(int n, const int* rowOffsets, const int* columnIndices, const double* weights,
                            const int* mate, int* proposal) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int best = -1;
        double score = 0;
        Key priority = 0;
        if (mate[i] < 0) {
            for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
                int c = columnIndices[j];
                double s = weights[j];
                if (c == i || mate[c] >= 0 || s <= 0) {
                    continue;
                }
                if (s < score) {
                    continue;
                }
                Key candidate = edgePriority(i, c);
                if (s > score ||
                    (s == score && (best < 0 || candidate > priority || (candidate == priority && c < best)))) {
                    best = c;
                    score = s;
                    priority = candidate;
                }
            }
        }
        proposal[i] = best;
    }

    /*!
     * @brief 接受互相提议的端点对。
     * @param[in] n 本阶段工作维度。
     * @param[in] proposal 每个细点的提议。
     * @param[in] mate 当前配对端点。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 全部提议已由上一内核写完；每个线程仅写本端点，避免读写快照混用。
     * @code
     * accept(n,proposal,mate);
     * @endcode
     */
    __global__ void accept(int n, const int* proposal, int* mate) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int p = proposal[i];
        if (p >= 0 && proposal[p] == i) {
            mate[i] = p;
        }
    }

    /*!
     * @brief 标记未匹配点或匹配对较小端点为根。
     * @param[in] n 本阶段工作维度。
     * @param[in] mate 当前配对端点。
     * @param[in] flags 扫描或校验标志。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 额外尾哨兵为零，后续排他扫描同时产生连续编号和聚合总数。
     * @code
     * roots(n,mate,flags);
     * @endcode
     */
    __global__ void roots(int n, const int* mate, int* flags) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i <= n) {
            flags[i] = (i < n && (mate[i] < 0 || i < mate[i])) ? 1 : 0;
        }
    }

    /*!
     * @brief 用根前缀和生成每个细点的连续聚合编号。
     * @param[in] n 本阶段工作维度。
     * @param[in] mate 当前配对端点。
     * @param[in] prefix 排他前缀和。
     * @param[in] map 细到粗聚合映射，规范化时允许为空。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 配对两端读取相同根编号；未匹配点读取自身编号。
     * @code
     * assign(n,mate,prefix,map);
     * @endcode
     */
    __global__ void assign(int n, const int* mate, const int* prefix, int* map) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            map[i] = prefix[mate[i] < 0 ? i : min(i, mate[i])];
        }
    }

    /*!
     * @brief 原地组合细到中间层和中间到粗层的映射。
     * @param[in] n 本阶段工作维度。
     * @param[in] map 细到粗聚合映射，规范化时允许为空。
     * @param[in] second 中间到粗层映射。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 每线程只改一个细点，第二映射只读且与输出不别名。
     * @code
     * compose(n,map,second);
     * @endcode
     */
    __global__ void compose(int n, int* map, const int* second) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            map[i] = second[map[i]];
        }
    }

    /*!
     * @brief 按第一阶段映射收缩图，过滤内部边，生成待最大权归并的跨聚合边。
     * @param[in] n 本阶段维度或条目数。
     * @param[in] rowOffsets 当前设备上的rowOffsets数组或参数。
     * @param[in] columnIndices 当前设备上的columnIndices数组或参数。
     * @param[in] entries 当前设备上的entries数组或参数。
     * @param[in] map 当前设备上的map数组或参数。
     * @param[in] offsets 当前设备上的offsets数组或参数。
     * @param[in] keys 当前设备上的keys数组或参数。
     * @param[in] values 当前设备上的values数组或参数。
     * @param[in] bits 当前设备上的bits数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @code
     * mapGraph<<<blocks,256>>>(n,rowOffsets,columnIndices,entries,map,offsets,keys,values,bits);
     * @endcode
     */
    __global__ void mapGraph(int n, const int* rowOffsets, const int* columnIndices, const double* entries,
                             const int* map, int* offsets, Key* keys, double* values, int bits) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int pos = keys ? offsets[i] : 0;
        for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
            if (map[i] != map[columnIndices[j]] && entries[j] > 0) {
                if (keys) {
                    keys[pos] = sortKey(map[i], map[columnIndices[j]], bits);
                    values[pos] = entries[j];
                }
                ++pos;
            }
        }
        if (!keys) {
            offsets[i] = pos;
        }
    }

    /*!
     * @brief 按聚合编号写入最多四个成员槽。
     * @param[in] n 本阶段工作维度。
     * @param[in] map 细到粗聚合映射，规范化时允许为空。
     * @param[in] sizes 各聚合成员数。
     * @param[in] members 排序成员表。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 整数原子计数只决定临时槽位；随后排序保证最终成员次序确定。
     * @code
     * slotMembers(n,map,sizes,members);
     * @endcode
     */
    __global__ void slotMembers(int n, const int* map, int* sizes, int* members) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int c = map[i], slot = atomicAdd(sizes + c, 1);
        members[size_t(c) * 4 + slot] = i;
    }

    /*!
     * @brief 对每个聚合的最多四个成员按细点编号排序。
     * @param[in] n 本阶段工作维度。
     * @param[in] sizes 各聚合成员数。
     * @param[in] members 排序成员表。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 固定小容量使用插入排序，与原子填充的到达顺序无关。
     * @code
     * sortMembers(n,sizes,members);
     * @endcode
     */
    __global__ void sortMembers(int n, const int* sizes, int* members) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= n) {
            return;
        }
        int* m = members + size_t(c) * 4;
        for (int i = 1; i < sizes[c]; ++i) {
            int v = m[i], j = i;
            while (j > 0 && m[j - 1] > v) {
                m[j] = m[j - 1];
                --j;
            }
            m[j] = v;
        }
    }

    /*!
     * @brief 单点基于轮前快照向大小为二或三的聚合提议，强度相同取较小目标编号。
     * @param[in] n 本阶段维度或条目数。
     * @param[in] rowOffsets 当前设备上的rowOffsets数组或参数。
     * @param[in] columnIndices 当前设备上的columnIndices数组或参数。
     * @param[in] weights 当前设备上的weights数组或参数。
     * @param[in] map 当前设备上的map数组或参数。
     * @param[in] sizes 当前设备上的sizes数组或参数。
     * @param[in] proposal 当前设备上的proposal数组或参数。
     * @param[in] scores 当前设备上的scores数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @code
     * proposeAbsorption<<<blocks,256>>>(n,rowOffsets,columnIndices,weights,map,sizes,proposal,scores);
     * @endcode
     */
    __global__ void proposeAbsorption(int n, const int* rowOffsets, const int* columnIndices, const double* weights,
                                      const int* map, const int* sizes, int* proposal, double* scores) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        int best = -1;
        double score = 0;
        if (sizes[map[i]] == 1) {
            for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
                int c = map[columnIndices[j]];
                double s = weights[j];
                if (sizes[c] < 2 || sizes[c] >= 4 || s <= 0) {
                    continue;
                }
                if (s > score || (s == score && (best < 0 || c < best))) {
                    best = c;
                    score = s;
                }
            }
        }
        proposal[i] = best;
        scores[i] = score;
    }

    /*!
     * @brief 目标按剩余容量接收单点来源，按强度降序及细点编号升序排序，并写入新映射。
     * @param[in] coarse 本阶段维度或条目数。
     * @param[in] rowOffsets 当前设备上的rowOffsets数组或参数。
     * @param[in] columnIndices 当前设备上的columnIndices数组或参数。
     * @param[in] sizes 当前设备上的sizes数组或参数。
     * @param[in] members 当前设备上的members数组或参数。
     * @param[in] proposal 当前设备上的proposal数组或参数。
     * @param[in] scores 当前设备上的scores数组或参数。
     * @param[in] nextMap 当前设备上的nextMap数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @details 通过去重避免同一来源被多个成员的邻接重复接收，最多接收两点，禁止轮内级联。
     * @code
     * acceptAbsorption<<<blocks,256>>>(coarse,rowOffsets,columnIndices,sizes,members,proposal,scores,nextMap);
     * @endcode
     */
    __global__ void acceptAbsorption(int coarse, const int* rowOffsets, const int* columnIndices, const int* sizes,
                                     const int* members, const int* proposal, const double* scores, int* nextMap) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= coarse || sizes[c] < 2 || sizes[c] >= 4) {
            return;
        }
        int selected[2] = {-1, -1};
        double weights[2] = {-1, -1};
        const int capacity = 4 - sizes[c];
        for (int k = 0; k < sizes[c]; ++k) {
            int row = members[size_t(c) * 4 + k];
            for (int j = rowOffsets[row]; j < rowOffsets[row + 1]; ++j) {
                int i = columnIndices[j];
                if (proposal[i] != c || i == selected[0] || i == selected[1]) {
                    continue;
                }
                double s = scores[i];
                for (int q = 0; q < capacity; ++q) {
                    if (s > weights[q] || (s == weights[q] && i < selected[q])) {
                        for (int r = capacity - 1; r > q; --r) {
                            selected[r] = selected[r - 1];
                            weights[r] = weights[r - 1];
                        }
                        selected[q] = i;
                        weights[q] = s;
                        break;
                    }
                }
            }
        }
        for (int q = 0; q < capacity; ++q) {
            if (selected[q] >= 0) {
                nextMap[selected[q]] = c;
            }
        }
    }

    /*!
     * @brief 标记非空聚合，供前缀扫描压缩空编号。
     * @param[in] n 本阶段工作维度。
     * @param[in] sizes 各聚合成员数。
     * @param[in] flags 扫描或校验标志。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 包含额外零哨兵，不直接修改当前细到粗映射。
     * @code
     * occupied(n,sizes,flags);
     * @endcode
     */
    __global__ void occupied(int n, const int* sizes, int* flags) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c <= n) {
            flags[c] = (c < n && sizes[c] > 0) ? 1 : 0;
        }
    }

    /*!
     * @brief 把固定四槽成员表按扫描偏移压缩为有序成员 CSR，并累计规模直方图。
     * @param[in] coarse 本阶段维度或条目数。
     * @param[in] sizes 当前设备上的sizes数组或参数。
     * @param[in] slots 当前设备上的slots数组或参数。
     * @param[in] offsets 当前设备上的offsets数组或参数。
     * @param[out] out 当前设备上的out数组或参数。
     * @param[in] histogram 当前设备上的histogram数组或参数。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
     * @code
     * packMembers<<<blocks,256>>>(coarse,sizes,slots,offsets,out,histogram);
     * @endcode
     */
    __global__ void packMembers(int coarse, const int* sizes, const int* slots, const int* offsets, int* out,
                                int* histogram) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= coarse) {
            return;
        }
        for (int k = 0; k < sizes[c]; ++k) {
            out[offsets[c] + k] = slots[size_t(c) * 4 + k];
        }
        if (histogram && sizes[c]) {
            atomicAdd(histogram + sizes[c] - 1, 1);
        }
    }

    /*!
     * @brief 在单线程块共享内存中执行最多 64 阶的部分主元 LU。
     * @param[in] n 阶数。

     * @param[in] rowOffsets CSR 偏移。

     * @param[in] columnIndices 列号。

     * @param[in] a 系数。
     * @param[out] lu 输出因子。

     * @param[in] pivots 逐步主元。

     * @param[in] bad 奇异或非有限标志。
     * @pre n 在 1..64，规范 CSR，以 64 线程启动单个块。

     * @note 无返回值。
     * @details 以矩阵最大绝对值缩放 64*epsilon 阈值。选主元、换行、消元间均块同步。
     * 失败状态由全部线程统一读取并退出，避免同步分歧。
     * @code
     * factor<<<1,64>>>(n,rp,ci,a,lu,pivots,bad);
     * @endcode
     */
    __global__ void factor(int n, const int* rowOffsets, const int* columnIndices, const double* a, double* lu,
                           int* pivots, int* bad) {
        __shared__ double m[64 * 64], rowScale[64], scale;
        __shared__ int pivot, failed;
        int row = threadIdx.x;
        double maximum = 0;
        if (row < n) {
            for (int j = 0; j < n; ++j) {
                m[row * n + j] = 0;
            }
            for (int j = rowOffsets[row]; j < rowOffsets[row + 1]; ++j) {
                m[row * n + columnIndices[j]] = a[j];
                maximum = fmax(maximum, fabs(a[j]));
            }
        }
        rowScale[row] = maximum;
        __syncthreads();
        if (row == 0) {
            scale = 0;
            for (int i = 0; i < n; ++i) {
                scale = fmax(scale, rowScale[i]);
            }
            failed = 0;
            *bad = 0;
        }
        __syncthreads();
        for (int k = 0; k < n; ++k) {
            if (row == 0) {
                pivot = k;
                for (int i = k + 1; i < n; ++i) {
                    if (fabs(m[i * n + k]) > fabs(m[pivot * n + k])) {
                        pivot = i;
                    }
                }
                if (!isfinite(m[pivot * n + k]) || fabs(m[pivot * n + k]) <= 64 * 2.2204460492503131e-16 * scale) {
                    failed = 1;
                }
                pivots[k] = pivot;
            }
            __syncthreads();
            if (failed) {
                if (row == 0) {
                    *bad = 1;
                }
                return;
            }
            if (pivot != k && row < n) {
                double v = m[pivot * n + row];
                m[pivot * n + row] = m[k * n + row];
                m[k * n + row] = v;
            }
            __syncthreads();
            if (row > k && row < n) {
                m[row * n + k] /= m[k * n + k];
                for (int j = k + 1; j < n; ++j) {
                    m[row * n + j] -= m[row * n + k] * m[k * n + j];
                }
            }
            __syncthreads();
        }
        for (int i = row; i < n * n; i += 64) {
            lu[i] = m[i];
            if (!isfinite(m[i])) {
                atomicExch(bad, 1);
            }
        }
    }

    /*!
     * @brief 使用缓存主元和 LU 在 GPU 上求解粗方程。
     * @param[in] n 本阶段工作维度。
     * @param[in] lu 缓存 LU。
     * @param[in] pivots 逐步交换主元。
     * @param[in] b 右端项。
     * @param[out] x 输出近似解。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 单块先置换右端，再依次前后代入，共享 double 向量允许 rhs/x 别名。
     * @code
     * triangular(n,lu,pivots,b,x);
     * @endcode
     */
    template <linalg::Scalar T>
    __global__ void triangular(int n, const double* lu, const int* pivots, const T* b, T* x) {
        __shared__ double v[64];
        int row = threadIdx.x;
        if (row < n) {
            v[row] = b[row];
        }
        __syncthreads();
        if (row == 0) {
            for (int k = 0; k < n; ++k) {
                double t = v[k];
                v[k] = v[pivots[k]];
                v[pivots[k]] = t;
            }
        }
        __syncthreads();
        for (int k = 0; k < n; ++k) {
            if (row > k && row < n) {
                v[row] -= lu[row * n + k] * v[k];
            }
            __syncthreads();
        }
        for (int k = n - 1; k >= 0; --k) {
            if (row == k) {
                v[row] /= lu[row * n + row];
            }
            __syncthreads();
            if (row < k) {
                v[row] -= lu[row * n + k] * v[k];
            }
            __syncthreads();
        }
        if (row < n) {
            x[row] = v[row];
        }
    }

    /*!
     * @brief 按有序成员表逐聚合求和限制细向量。
     * @param[in] n 本阶段工作维度。
     * @param[in] rowOffsets CSR 行偏移。
     * @param[in] members 排序成员表。
     * @param[in] fine 细向量。
     * @param[in] coarse 粗层维度或粗向量。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 每个粗点由单线程写入，不用浮点原子操作；运算次序由成员编号确定。
     * @code
     * restrictKernel(n,rowOffsets,members,fine,coarse);
     * @endcode
     */
    template <linalg::Scalar T>
    __global__ void restrictKernel(int n, const int* rowOffsets, const int* members, const T* fine, T* coarse) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            T sum = 0;
            for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
                sum += fine[members[j]];
            }
            coarse[i] = sum;
        }
    }

    /*!
     * @brief 按细到粗映射延拓并累加粗层修正。
     * @param[in] n 本阶段工作维度。
     * @param[in] map 细到粗聚合映射，规范化时允许为空。
     * @param[in] coarse 粗层维度或粗向量。
     * @param[in] fine 细向量。
     * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
     * @note 无返回值。
     * @details 每个细点只读一个粗值并更新自身，保留细层当前近似解。
     * @code
     * prolongKernel(n,map,coarse,fine);
     * @endcode
     */
    template <linalg::Scalar T>
    __global__ void prolongKernel(int n, const int* map, const T* coarse, T* fine) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            fine[i] += coarse[map[i]];
        }
    }

    /*!
     * @brief 按元素将设备数组转换为目标数值类型。
     * @tparam A 输入元素类型。
     * @tparam B 可从 A 转换的输出元素类型。
     * @param[in] n 元素数。
     * @param[in] in 长度为 n 的设备输入数组。
     * @param[out] out 长度为 n 的设备输出数组。
     * @pre 输入值须可安全转换为目标类型，输入输出不得部分重叠。
     * @note 每个线程转换一个元素，无返回值。
     */
    template <BufferElement A, BufferElement B>
        requires std::convertible_to<A, B>
    __global__ void convert(size_t n, const A* in, B* out) {
        size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) {
            out[i] = static_cast<B>(in[i]);
        }
    }
} // namespace emberfield::kernels::aggregation
