/**
 * @file include/Core/Operators/Sparse/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 借用数组和临时空间的计算接口。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::operators::aggregation {
    using Key = unsigned long long;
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
     * mapEntries(n,rowOffsets,columnIndices,entries,map,keys,values,bits);
     * @endcode
     */
    void mapEntries(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                    Key* keys, double* values, int bits);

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
    void unpack(int nnz, const Key* keys, const double* v, int* counts, int* columnIndices, double* entries, int bits);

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
    void validate(int n, const int* rowOffsets, const int* columnIndices, const double* a, int* bad, double* maximum);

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
    void checkCanonical(int n, int nnz, const int* rowOffsets, const int* columnIndices, const double* entries,
                        int* flags);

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
     * strength(n,rowOffsets,columnIndices,entries,maximum,threshold,keys,weights,count,bits);
     * @endcode
     */
    void strength(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const double* maximum,
                  double threshold, Key* keys, double* weights, int* count, int bits);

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
    void propose(int n, const int* rowOffsets, const int* columnIndices, const double* weights, const int* mate,
                 int* proposal);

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
    void accept(int n, const int* proposal, int* mate);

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
    void roots(int n, const int* mate, int* flags);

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
    void assign(int n, const int* mate, const int* prefix, int* map);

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
    void compose(int n, int* map, const int* second);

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
     * mapGraph(n,rowOffsets,columnIndices,entries,map,offsets,keys,values,bits);
     * @endcode
     */
    void mapGraph(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                  int* offsets, Key* keys, double* values, int bits);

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
    void slotMembers(int n, const int* map, int* sizes, int* members);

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
    void sortMembers(int n, const int* sizes, int* members);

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
     * proposeAbsorption(n,rowOffsets,columnIndices,weights,map,sizes,proposal,scores);
     * @endcode
     */
    void proposeAbsorption(int n, const int* rowOffsets, const int* columnIndices, const double* weights,
                           const int* map, const int* sizes, int* proposal, double* scores);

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
     * acceptAbsorption(coarse,rowOffsets,columnIndices,sizes,members,proposal,scores,nextMap);
     * @endcode
     */
    void acceptAbsorption(int coarse, const int* rowOffsets, const int* columnIndices, const int* sizes,
                          const int* members, const int* proposal, const double* scores, int* nextMap);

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
    void occupied(int n, const int* sizes, int* flags);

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
     * packMembers(coarse,sizes,slots,offsets,out,histogram);
     * @endcode
     */
    void packMembers(int coarse, const int* sizes, const int* slots, const int* offsets, int* out, int* histogram);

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
     * factor(n,rp,ci,a,lu,pivots,bad);
     * @endcode
     */
    void factor(int n, const int* rowOffsets, const int* columnIndices, const double* a, double* lu, int* pivots,
                int* bad);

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
    void triangular(int n, const double* lu, const int* pivots, const T* b, T* x);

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
    void restrictKernel(int n, const int* rowOffsets, const int* members, const T* fine, T* coarse);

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
    void prolongKernel(int n, const int* map, const T* coarse, T* fine);

    template <BufferElement A, BufferElement B>
        requires std::convertible_to<A, B>
    void convert(size_t n, const A* in, B* out);

} // namespace emberfield::operators::aggregation
