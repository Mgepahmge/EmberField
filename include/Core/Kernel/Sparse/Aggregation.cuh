/**
 * @file include/Core/Kernel/Sparse/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 AMG 强图、匹配、层传输和粗矩阵计算所需的设备步骤。
 *
 * @details 实现 AMG
 * 从细矩阵到粗层求解所需的稀疏设备操作。坐标编码和解包连接上层排序及规约。强连接构造、互选匹配和单点吸收建立聚合映射，成员表支持限制和延拓。粗层
 * LU 与三角求解在单块共享内存中完成。调用方组织各阶段的扫描、排序、同步和状态检查。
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
     * @brief 将一对非负 32 位编号编码成行在高位的键。
     *
     * @details 行号占高 32 位，列号占低 32 位。该固定布局用于给无向边构造可复现的优先级输入。
     *
     * @param[in] r 行或起点编号。
     * @param[in] c 列或终点编号。
     * @return 组合后的无符号 64 位键。
     */
    __device__ Key key(int r, int c) { return (Key(unsigned(r)) << 32) | unsigned(c); }

    /*!
     * @brief 按指定列位宽打包稀疏行列坐标。
     *
     * @details 将 r 左移 bits 位后与 c 按位或。合法键的无符号顺序等同于先行后列排序，低 bits 位供 unpack
     * 恢复列号。行列范围相同时，去重可直接比较键。
     *
     * @param[in] r 非负行号。
     * @param[in] c 非负列号，占用至多 bits 位。
     * @param[in] bits 列字段位宽，移位及组合须在 64 位键内有效。
     * @return 供基数排序和按键规约使用的坐标键。
     */
    __device__ Key sortKey(int r, int c, int bits) { return (Key(unsigned(r)) << bits) | unsigned(c); }

    /*!
     * @brief 为无向边生成确定性的平局优先级。
     *
     * @details
     * 先按端点编号升序编码，再通过固定的异或移位与无符号乘法混合。两个端点以相反次序调用时得到相同的值。互选匹配先比较强度，再比较此优先级，最后比较邻点编号。
     *
     * @param[in] i 非负端点编号。
     * @param[in] j 非负端点编号。
     * @return 可按无符号整数大小比较的优先级。
     */
    __device__ Key edgePriority(int i, int j) {
        Key h = key(min(i, j), max(i, j));
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }

    /*!
     * @brief 把 CSR 条目映射为可排序的坐标键和值。
     *
     * @details 一个线程扫描原矩阵的一行，按原条目下标写出键和值。map
     * 非空时行列均经同一映射，条目表示粗网格中对应的一项细矩阵贡献。map
     * 为空时保留原坐标，可用于规范化输入。索引写入位置沿用原 CSR 槽，因此不同线程无写冲突。
     *
     * @par 后续组合
     * 多个原条目可以映射到相同坐标。例如两端点属于同一聚合时，原非对角项会成为粗对角贡献。上层按键排序并求和实现 PᵀAP
     * 中的条目合并。此核保留显式零与重复键，工作量为 O(n+nnz)。
     *
     * @param[in] n 原矩阵行数。
     * @param[in] rowOffsets 长度为 n+1 的原 CSR 偏移。
     * @param[in] columnIndices 原 CSR 列号。
     * @param[in] entries 与列号同序的系数。
     * @param[in] map 可空的细编号到聚合编号映射，覆盖全部行列索引。
     * @param[out] keys 按原 CSR 槽写出的坐标键。
     * @param[out] values 与键同序的原始数值。
     * @param[in] bits 目标列号所需位宽。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 解码排序规约后的条目并统计每行存储项数。
     *
     * @details 一个线程读取一个键，以右移得到行号，以低位掩码得到列号。列号和 v[j] 原序写出，并对所属行的 counts
     * 原子加一。调用前清零计数区，调用后由上层做排他扫描得到 CSR
     * 行偏移。对同一行的计数累加顺序不影响结果，列索引的最终顺序由键的输入顺序决定。
     *
     * @param[in] nnz 规约后的唯一条目数。
     * @param[in] keys 按行列顺序排列的唯一坐标键。
     * @param[in] v 与键同序的数值。
     * @param[in,out] counts 按行的零初始化计数区，额外扫描哨兵由上层保留为零。
     * @param[out] columnIndices 长度为 nnz 的设备列号。
     * @param[out] entries 长度为 nnz 的设备数值。
     * @param[in] bits 与编码时相同的列位宽。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 提取行内非对角最大幅值并检查 AMG 所需的对角。
     *
     * @details
     * 每线程扫描一行，检查所有系数有限，并将对角值与非对角绝对值最大值分别记录。对角初始为零，缺失对角与显式零对角均触发失败。有负号的有限非零对角可通过，前提是其倒数仍有限。若
     * maximum 非空，每行写出非对角绝对值最大值，空非对角集合对应零。其结果供强连接阈值归一化，失败时仍可能写出。
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rowOffsets 已验证的 CSR 行偏移。
     * @param[in] columnIndices 已验证的列号。
     * @param[in] a CSR 系数。
     * @param[in,out] bad 预先清零的状态字，发现无效系数或对角时置 1。
     * @param[out] maximum 可空的 n 项行幅值输出。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 分开记录 CSR 结构或数值错误与行内重排需求。
     *
     * @details 每线程负责一行。先核对首尾偏移与本行区间，区间非法时原子设置值为 2
     * 的标志位后退出本行，避免按非法偏移读取条目。区间合法时逐项检查列范围、系数有限性和严格升序。越界列或非有限系数置位
     * 2，非递增或重复列置位
     * 1。多个线程通过原子或合并两类标志，结果可能同时含两位。上层优先拒绝结构或数值错误，单独的顺序标志可进入排序、合并流程。
     *
     * @param[in] n 方阵阶数。
     * @param[in] nnz 已分配的有效条目数。
     * @param[in] rowOffsets 可访问的 n+1 项偏移，即使其中数值有误。
     * @param[in] columnIndices 可访问的 nnz 项列号。
     * @param[in] entries 可访问的 nnz 项系数。
     * @param[in,out] flags 预先清零的设备位掩码。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 按行最大幅值筛选强连接，并为每个入选项生成双向边。
     *
     * @details 把数值矩阵的非对角耦合变为可供互选匹配读取的对称正权图。
     *
     * @par 强度判据
     * 每线程扫描一行。对非对角项 A_ic，在 maximum[i]>0 时计算 w=|A_ic|/maximum[i]，仅保留 w>=threshold 且 w>0
     * 的项。纯对角行不产生边。每个入选项生成 (i,c) 与 (c,i) 两个同权坐标。
     *
     * @par 计数、扫描与填充
     * 第一次调用传空 keys，计算每行输出条目数并写
     * count[i]。上层将计数排他扫描为输出起点，再用同一矩阵与阈值调用填充路径。各线程使用扫描后的区间写键和值。原矩阵的两个条目可能生成同一个强连接坐标，调用层对排序后的重复键取最大权重。例如
     * A_12 与 A_21 都入选时，两个方向最终各保留两者中的较大归一化权重。两次遍历各为 O(n+nnz)。
     *
     * @par 行输出示例
     * 若某行保留两个非对角项，该行计数为 4。若扫描后起点为 6，
     * 该线程在槽 6、7 写出第一条边及其反向边，在槽 8、9 写出第二对。
     * 调用方在 n 个行计数之后留一个零哨兵，对 n+1 项执行排他扫描，
     * 以末项取得输出总数，再按该数量分配键和值。
     *
     * @param[in] n 原矩阵阶数。
     * @param[in] rowOffsets 已验证的 CSR 行偏移。
     * @param[in] columnIndices 原 CSR 列号。
     * @param[in] entries 原矩阵系数。
     * @param[in] maximum 每行非对角绝对值的最大值。
     * @param[in] threshold 强度筛选阈值。
     * @param[out] keys 空指针表示计数，非空时接收双向边键。
     * @param[out] weights 填充路径的边权输出。
     * @param[in,out] count 计数路径输出各行条目数，填充路径借用扫描后的行起点。
     * @param[in] bits 图列坐标位宽。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 由未匹配顶点选择一个当前可用的最强邻点。
     *
     * @details 每线程从一份稳定的 mate 快照读取状态。已匹配顶点直接写
     * -1。其余顶点遍历本行边，排除自环、已匹配邻点和非正权重。先以边权降序选择，同权再以无向边优先级降序选择，若仍相同则选更小的邻点编号。没有候选也写
     * -1。随后须等本轮所有提议完成再提交 accept。
     *
     * @param[in] n 细图顶点数。
     * @param[in] rowOffsets 强连接图行偏移。
     * @param[in] columnIndices 邻点编号。
     * @param[in] weights 与邻点同序的有限边权。
     * @param[in] mate 当前对称配对表，负值表示未配对。
     * @param[out] proposal 长度为 n 的目标提议表。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 接受同一轮中彼此指向的顶点对。
     *
     * @details 每线程读取 proposal[i]，若其非负且对应邻点也提出 i，则更新自己的
     * mate[i]。双方各自写本顶点，不竞争同一槽。未形成互选的顶点沿用原配对。提议以只读快照使用，后续匹配轮应在本核完成后重新生成提议。
     *
     * @param[in] n 顶点数。
     * @param[in] proposal 已完成的长度为 n 的提议表，目标为合法邻点或负值。
     * @param[in,out] mate 长度为 n 的配对表。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 标记初始聚合代表和末端扫描哨兵。
     *
     * @details 单点以自身为代表，互选配对以较小端点为代表。线程按点写布尔标志，并令 flags[n] 为零。对 n+1
     * 项做排他扫描后，代表位置的前缀和给出零起始的聚合编号，末项给出总聚合数。
     *
     * @param[in] n 顶点数，启动范围覆盖 n+1 项。
     * @param[in] mate 对称配对表，负值表示单点。
     * @param[out] flags 长度为 n+1 的代表标记。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void roots(int n, const int* mate, int* flags) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i <= n) {
            flags[i] = (i < n && (mate[i] < 0 || i < mate[i])) ? 1 : 0;
        }
    }

    /*!
     * @brief 将单点与配对点映射到连续聚合编号。
     *
     * @details 每线程找到所属代表，单点取自身，配对取两端较小编号。读取代表所在位置的排他前缀和并写入
     * map，因此两个配对端点得到相同编号。
     *
     * @param[in] n 顶点数。
     * @param[in] mate 与 roots 阶段一致的配对表。
     * @param[in] prefix 代表标志的排他前缀和。
     * @param[out] map 长度为 n 的细点到聚合映射。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void assign(int n, const int* mate, const int* prefix, int* map) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            map[i] = prefix[mate[i] < 0 ? i : min(i, mate[i])];
        }
    }

    /*!
     * @brief 原位复合两级编号映射。
     *
     * @details 每线程读取旧 map[i] 作为 second 的下标并覆盖 map[i]。例如旧映射为细点到旧聚合，second
     * 为旧聚合到压缩聚合，则输出可直接定位到压缩后的编号。各线程只写自身位置，second 需保持稳定。
     *
     * @param[in] n 第一级映射长度。
     * @param[in,out] map 输入细编号到中间编号，输出细编号到目标编号。
     * @param[in] second 可覆盖全部中间编号的独立只读映射。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void compose(int n, int* map, const int* second) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            map[i] = second[map[i]];
        }
    }

    /*!
     * @brief 映射聚合间正权边以构造下一层强连接图。
     *
     * @details 每线程扫描一个细图顶点的邻接行。映射两端点后，仅输出跨聚合且权重大于零的边，聚合内部边被略过。空 keys
     * 路径计算每细行的边数，填充路径以扫描后的 offsets[i]
     * 为输出起点。两次调用必须使用同一个图及映射。多个细边可能映射到同一聚合边，上层排序后取最大权重再形成粗图 CSR。
     *
     * @param[in] n 细图点数。
     * @param[in] rowOffsets 细图 CSR 行偏移。
     * @param[in] columnIndices 细图邻点号。
     * @param[in] entries 细图边权。
     * @param[in] map 从细图点到粗聚合的映射。
     * @param[in,out] offsets 计数路径写边数，填充路径读扫描起点。
     * @param[out] keys 可空的粗边坐标键输出。
     * @param[out] values 填充路径的粗边权重输出。
     * @param[in] bits 粗图列位宽。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 把每个细节点登记到所属聚合的四槽成员区。
     *
     * @details 每点用 atomicAdd 增加所属聚合的计数，返回的旧计数即该点独占的槽号。写入位置为
     * 4*c+slot。槽序受线程执行顺序影响，后续 sortMembers
     * 将有效成员按细编号排序。调用者保证每个聚合最多四点，因为此核直接寻址。
     *
     * @param[in] n 细点数。
     * @param[in] map 长度为 n 的有效聚合编号表。
     * @param[in,out] sizes 已清零的聚合计数区。
     * @param[out] members 每个聚合四项的固定槽缓冲。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 原位排序每个聚合的有效成员槽。
     *
     * @details 每线程处理一个聚合，以插入排序整理前 sizes[c]
     * 个成员。由于每组至多四点，局部工作为常数。后续接受吸收提议和限制规约均可沿稳定的细节点编号顺序读取。
     *
     * @param[in] n 聚合数。
     * @param[in] sizes 每组有效成员数，范围为 0 到 4。
     * @param[in,out] members 每组四槽，写入只覆盖有效前缀。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 为单点聚合挑选仍有容量的相邻聚合。
     *
     * @details 每线程处理一个细点，通过旧 map 和 sizes 判断它是否为单点。对单点扫描正权邻边，仅考虑大小为 2 或 3
     * 的目标聚合，优先边权较大者，同权选择较小的目标聚合编号。同一目标可能由多条邻边到达，实际得分为选中的边权。每点写一个目标和分数，无法提议则为
     * -1 和 0。调用者在本阶段保持成员与大小快照稳定。
     *
     * @param[in] n 细图点数。
     * @param[in] rowOffsets 强连接图行偏移。
     * @param[in] columnIndices 细邻点编号。
     * @param[in] weights 同序正边权。
     * @param[in] map 轮开始时的细点到聚合映射。
     * @param[in] sizes 每聚合的成员数。
     * @param[out] proposal 每细点的目标聚合或 -1。
     * @param[out] scores 每细点的选择分数。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 在四成员容量内接受各目标聚合收到的最佳单点提议。
     *
     * @details 在四成员容量内接受各目标聚合收到的最佳单点提议。
     *
     * @par 候选查找
     * 每线程负责一个大小为 2 或 3 的聚合，容量分别为 2 或 1。按其旧成员表遍历每个成员的邻接行，仅考虑 proposal
     * 指向本聚合的细点。利用对称强连接图，从目标成员反向找到提出吸收的单点。
     *
     * @par 排序与写回
     * 在最多两项的局部数组内按分数降序、细点编号升序挑选候选。同一细点可邻接多个目标成员，已选中的候选不重复占位。然后只把获选细点的新聚合编号写入
     * nextMap。每个细点只提出一个目标，因此不同目标线程写入互异位置。调用方事先把旧映射复制到
     * nextMap，随后用新映射重建大小与成员表，以便下一轮从完整快照读取。
     *
     * @param[in] coarse 聚合编号范围。
     * @param[in] rowOffsets 对称细图的 CSR 行偏移。
     * @param[in] columnIndices 细邻点号。
     * @param[in] sizes 轮开始时的成员数。
     * @param[in] members 按每组四槽保存的旧成员表。
     * @param[in] proposal 已完成的每细点目标提议。
     * @param[in] scores 与提议同序的得分。
     * @param[in,out] nextMap 预先复制旧映射的独立目标数组。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 标记吸收后仍有成员的聚合。
     *
     * @details 对 n 个聚合按 sizes[c]>0 写标记，并把 flags[n]
     * 设为零。排他扫描可给非空聚合分配连续编号，扫描末项为压缩后的聚合数。
     *
     * @param[in] n 压缩前聚合编号范围，启动覆盖 n+1 项。
     * @param[in] sizes 当前每组成员数。
     * @param[out] flags 长度为 n+1 的非空标记。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    __global__ void occupied(int n, const int* sizes, int* flags) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c <= n) {
            flags[c] = (c < n && sizes[c] > 0) ? 1 : 0;
        }
    }

    /*!
     * @brief 把各聚合的固定四槽成员压紧为 CSR 风格的列表。
     *
     * @details 每线程复制一组有效成员至 offsets 指定的连续区间，保留槽内顺序。若提供直方图，则按聚合大小 s 给
     * histogram[s-1] 原子加一。空聚合不写成员也不计入直方图。压紧列表用于限制算子的逐聚合求和。
     *
     * @param[in] coarse 聚合数。
     * @param[in] sizes 每组成员数，范围 0 到 4。
     * @param[in] slots 每组四槽的成员表。
     * @param[in] offsets 从成员数扫描得到的行偏移。
     * @param[out] out 连续成员列表。
     * @param[in,out] histogram 可空的四项直方图，统计前由调用方清零。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 用单线程块计算设备粗层矩阵的带部分主元 LU 分解。
     *
     * @details 共享内存保存小规模粗阵，块内线程协作消元，得到可重复应用的因子。
     *
     * @par 展开与选主元
     * 用一个 64 线程块处理至多 64 阶的规范
     * CSR。线程先清零对应的共享内存稠密行，按列号写入系数，同时记录原行最大绝对值。线程零将各行最大值合并为全矩阵固定尺度。对第
     * k 列选择 k 到 n-1 行中幅值最大的候选，平局保留先遇到的行，并记录本次交换位置。主元非有限或幅值不超过 64*double
     * epsilon*scale 时设置失败。
     *
     * @par 并行消元与同步
     * 1. 所有线程同步读取主元和失败标志。失败时线程零写 bad=1，整个块一致退出。
     * 2. 需要交换时，每个活动线程交换两行的一个列位置，包括已经写入的下三角倍乘系数。随后同步。
     * 3. k 以下每行由一个线程计算消元倍数，并更新该行的右下子矩阵。同步后再选择下一列主元。
     * 4.
     * 所有列处理后，线程协作写出行主序因子，同时检查最终每项有限。严格下三角保存单位下三角的倍乘系数，对角和上三角保存
     * U。
     *
     * @par 状态与资源
     * 共享内存容纳固定大小的稠密阵及行尺度。标量工作量 O(n³)，输出因子占 O(n²)。线程零在分解开始时初始化 bad。失败时
     * pivots 可能只写了一部分，最终因子的有限性检查也可能在写回期间失败，只有 bad 为零才可交给 triangular。
     *
     * @par 分解与应用示例
     * 调用方在首个阶段完成后读取 bad，确认成功才把完整的 LU 和主元表交给下一个阶段。
     * 两次启动均使用一个 64 线程块，因子可用于多个独立右端。
     *
     * @code{.cpp}
     * // 本函数接收已准备且与当前设备相容的缓冲区。
     * factor<<<1, 64>>>(n, rowOffsets, columnIndices, entries, lu, pivots, bad);
     * int status = 0;
     * if (cudaGetLastError() != cudaSuccess) {
     *     return false;
     * }
     * if (cudaMemcpy(&status, bad, sizeof(status), cudaMemcpyDeviceToHost) != cudaSuccess || status != 0) {
     *     return false;
     * }
     * triangular<<<1, 64>>>(n, lu, pivots, rhs, solution);
     * return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
     * @endcode
     *
     * @param[in] n 矩阵阶数，范围 1 到 64。
     * @param[in] rowOffsets 规范 CSR 行偏移。
     * @param[in] columnIndices 合法且行内严格升序的列号。
     * @param[in] a 原矩阵系数。
     * @param[out] lu 容纳 n*n 项的行主序因子。
     * @param[out] pivots n 项逐步行交换表。
     * @param[out] bad 单个设备状态字，零为成功。
     * @pre 只启动一个一维 64 线程块。矩阵结构与数值已验证，输出存储独立。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 使用设备粗层 LU 因子完成置换、前代和回代。
     *
     * @details 一个 64 线程块将右端读入 double 共享数组。线程零依分解时记录的顺序交换分量，得到 P*b。
     *
     * @par 逐列求解
     * 1. 前代从 k=0 到 n-1。行号大于 k 的线程各自减去 L_ik*v[k]，每列完成后同步。单位 L 对角无需除法。
     * 2. 回代从最后一列向前。第 k 个线程先除 U_kk，所有线程同步后，由行号小于 k
     * 的线程减去该已解分量的贡献。再次同步才进入下一列。
     * 3. 将共享解逐项转换到 T 并写入 x。内部计算保持 double，输出精度取决于
     * T。此入口依赖成功分解的因子，求解及转换后的有限性由调用层处理。工作量 O(n²)，共享工作区固定为 64 个 double。
     *
     * @tparam T 满足 linalg::Scalar 的右端及输出精度。
     * @param[in] n 已分解粗矩阵的阶数。
     * @param[in] lu 行主序 LU 因子。
     * @param[in] pivots 分解生成的逐步行交换表。
     * @param[in] b 长度为 n 的设备右端。
     * @param[out] x 长度为 n 的设备解。
     * @pre 只启动一个一维 64 线程块，n 在 1 到 64 之间且两个因子输入来自同一次成功分解。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 以聚合成员为组执行 Pᵀ 限制。
     *
     * @details 对分片常量延拓矩阵 P，一个细点只属于一个聚合且权重为
     * 1。因此一个粗点的限制值是所有成员的细向量值之和，成员数不同也不另行除以组大小。每线程按成员列表顺序累加到
     * T，再覆盖该粗分量。
     *
     * @tparam T 满足 linalg::Scalar 的向量精度。
     * @param[in] n 粗聚合数。
     * @param[in] rowOffsets 长度为 n+1 的成员列表偏移。
     * @param[in] members 按聚合压紧的细点索引。
     * @param[in] fine 细网格输入向量。
     * @param[out] coarse 长度为 n 的粗网格结果。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
     * @brief 将粗网格修正按聚合映射累加回细向量。
     *
     * @details 每个细点按 map[i] 取得所属粗聚合分量，在 fine[i]
     * 上做原地加法。多个细点可读取相同的粗分量，但写回位置互异。该操作执行 x_f←x_f+P*x_c，保留细层已经完成的平滑结果。
     *
     * @tparam T 满足 linalg::Scalar 的向量精度。
     * @param[in] n 细自由度数。
     * @param[in] map 长度为 n 的细点到粗聚合映射。
     * @param[in] coarse 粗层修正。
     * @param[in,out] fine 进入时保存当前解，退出时含延拓增量。
     * @pre 一维网格覆盖所有要处理的项。输入索引有效，设备数组容量满足对应布局。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
     */
    template <linalg::Scalar T>
    __global__ void prolongKernel(int n, const int* map, const T* coarse, T* fine) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            fine[i] += coarse[map[i]];
        }
    }

    /*!
     * @brief 逐项将设备数组转换为目标元素类型。
     *
     * @details 每线程处理一个元素，以 `static_cast<B>` 转换并覆盖对应输出。转换行为遵循所用类型的 C++
     * 规则。索引窄化、舍入及有限性由调用方按用途保证，例如转换 CSR 索引前校核其目标类型范围。
     *
     * @tparam A 可存入设备缓冲的输入元素类型。
     * @tparam B 可由 A 转换且可存入设备缓冲的输出元素类型。
     * @param[in] n 待转换条目数。
     * @param[in] in 长度为 n 的设备输入。
     * @param[out] out 长度为 n 的设备输出。
     * @pre 一维网格覆盖全部元素，输入和输出独立，数值满足目标类型范围。
     * @note 调用方按依赖顺序提交后续操作，主机访问输出前须等待设备工作完成。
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
