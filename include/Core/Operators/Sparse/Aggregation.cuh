/**
 * @file include/Core/Operators/Sparse/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 AMG 稀疏图和层传输的 GPU 操作。
 *
 * @details Operator 选择 kernel 启动配置，支持按阶段借用匹配缓冲区、粗细向量和转换数组。索引转换按 32 位或 64
 * 位设备表示派发。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>
namespace emberfield::operators::aggregation {
    using Key = unsigned long long;
    /*!
     * @brief 逐条映射矩阵坐标，为规范化或直接 Galerkin 生成键值数组。
     *
     * @details 按行提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] n 输入矩阵的行数。
     * @param[in] rowOffsets 长度为 n 加一的设备 CSR 行偏移。
     * @param[in] columnIndices 按 CSR 条目排列的细列号。
     * @param[in] entries 与列号同序的矩阵系数。
     * @param[in] map 可选的设备细点到粗点映射，空指针表示保留输入坐标。
     * @param[out] keys 每个输入 CSR 条目对应的排序键。
     * @param[out] values 每个输入 CSR 条目对应的矩阵系数。
     * @param[in] bits 列字段位宽，应覆盖所编码的列坐标。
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
     *
     * @details 按行提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] n 细层矩阵及强连接图的行数。
     * @param[in] rowOffsets 长度为 n 加一的设备 CSR 行偏移。
     * @param[in] columnIndices 每个 CSR 条目的细列号。
     * @param[in] entries 与列号同序的矩阵系数。
     * @param[in] maximum 每行的最大非对角绝对值，长度为 n。
     * @param[in] threshold 行归一化权重的保留阈值。
     * @param[out] keys 可空的压缩候选键数组，空时进入计数阶段。
     * @param[out] weights 输出候选的正权重，与键同序，计数阶段不访问。
     * @param[in,out] count 计数阶段写入各行槽数，写出阶段读取各行排他偏移。
     * @param[in] bits 排序键的列字段位宽。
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
     *
     * @details 按行提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] n 细连接图行数。
     * @param[in] rowOffsets 长度为 n 加一的设备图行偏移。
     * @param[in] columnIndices 每个图条目的细列号。
     * @param[in] entries 与细列号同序的边权。
     * @param[in] map 每个细点的聚合编号。
     * @param[in,out] offsets 计数阶段写入各行有效边数，写出阶段读取各行排他偏移。
     * @param[out] keys 可空的粗图坐标键，空时仅计数。
     * @param[out] values 与粗图键同序的细边权重，计数阶段不访问。
     * @param[in] bits 粗图排序键中列字段的位宽。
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
     *
     * @details 按行提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] n 细连接图的行数。
     * @param[in] rowOffsets 细连接图的设备 CSR 偏移。
     * @param[in] columnIndices 细连接图的邻接点编号。
     * @param[in] weights 与邻接条目同序的正连接权重。
     * @param[in] map 轮前细点到聚合的快照。
     * @param[in] sizes 轮前各聚合的成员数。
     * @param[out] proposal 每个细点选中的聚合编号或负一。
     * @param[out] scores 对应提议的边权，没有提议时为零。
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
     *
     * @details 按聚合提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] coarse 当前粗聚合总数。
     * @param[in] rowOffsets 细连接图的设备 CSR 偏移。
     * @param[in] columnIndices 与细图偏移对应的邻接点数组。
     * @param[in] sizes 轮前各聚合成员数。
     * @param[in] members 每个聚合四个槽位的轮前成员表。
     * @param[in] proposal 提议阶段为各细点选定的目标编号。
     * @param[in] scores 与 proposal 同序的提议权重。
     * @param[in,out] nextMap 初始化为轮前映射，接受后更新相应的细点条目。
     * @pre 上一阶段的结构与维度有效，当前设备正确，各数组容量满足对应阶段要求。
     * @note 无返回值。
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
     *
     * @details 按聚合提交设备任务。指定的工作量为零时直接返回。其余情况在默认流以 256
     * 个线程每块启动，设备地址的有效期须覆盖内核执行。
     *
     * 各阶段由调用方安排，需在读取结果前检查并同步设备操作。
     *
     * @param[in] coarse 粗聚合总数。
     * @param[in] sizes 每个粗聚合的有效成员数。
     * @param[in] slots 每个聚合四槽的设备成员表。
     * @param[in] offsets 按成员数排他扫描获得的各聚合输出起点。
     * @param[out] out 将成员去掉空槽后的连续设备数组。
     * @param[in,out] histogram 可空的四槽设备直方图，使用时应在启动前清零。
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
     *
     * @param[in] rowOffsets CSR 偏移。
     *
     * @param[in] columnIndices 列号。
     *
     * @param[in] a 系数。
     * @param[out] lu 输出因子。
     *
     * @param[in] pivots 逐步主元。
     *
     * @param[in] bad 奇异或非有限标志。
     * @pre n 在 1..64，规范 CSR，以 64 线程启动单个块。
     *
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
    void triangular(int n, const double* lu, const int* pivots, const float* b, float* x);
    void triangular(int n, const double* lu, const int* pivots, const double* b, double* x);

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
    void restrictKernel(int n, const int* rowOffsets, const int* members, const float* fine, float* coarse);
    void restrictKernel(int n, const int* rowOffsets, const int* members, const double* fine, double* coarse);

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
    void prolongKernel(int n, const int* map, const float* coarse, float* fine);
    void prolongKernel(int n, const int* map, const double* coarse, double* fine);

    namespace detail {
        void convertNumeric(size_t n, const float* in, float* out);
        void convertNumeric(size_t n, const float* in, double* out);
        void convertNumeric(size_t n, const float* in, std::int32_t* out);
        void convertNumeric(size_t n, const float* in, std::int64_t* out);
        void convertNumeric(size_t n, const double* in, float* out);
        void convertNumeric(size_t n, const double* in, double* out);
        void convertNumeric(size_t n, const double* in, std::int32_t* out);
        void convertNumeric(size_t n, const double* in, std::int64_t* out);
        void convertNumeric(size_t n, const std::int32_t* in, float* out);
        void convertNumeric(size_t n, const std::int32_t* in, double* out);
        void convertNumeric(size_t n, const std::int32_t* in, std::int32_t* out);
        void convertNumeric(size_t n, const std::int32_t* in, std::int64_t* out);
        void convertNumeric(size_t n, const std::int64_t* in, float* out);
        void convertNumeric(size_t n, const std::int64_t* in, double* out);
        void convertNumeric(size_t n, const std::int64_t* in, std::int32_t* out);
        void convertNumeric(size_t n, const std::int64_t* in, std::int64_t* out);
    } // namespace detail
    template <class T>
    concept ConversionElement = linalg::Scalar<T> || CsrIndex<T>;

    template <ConversionElement T>
    using ConversionStorage =
        std::conditional_t<CsrIndex<T>, std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>, T>;

    /*!
     * @brief 按目标精度或索引宽度逐元素转换设备数组。
     *
     * @details
     * 实数和结构索引可采用不同的内存元素表示，结构索引用 CUDA 支持的固定 32 位或 64 位表示派发转换。kernel
     * 按对应输入逻辑类型逐项转换并写入目标。
     *
     * 调用仅提交对应启动，调用方在读取结果前检查设备状态和完成条件。转换前确认值域可用目标类型表达；此原语不承担索引容量或有限值检查。
     *
     * @tparam A 来源精度或索引类型。
     * @tparam B 目标精度或索引类型。
     * @param[in] n 元素个数。
     * @param[in] in 只读设备数据。
     * @param[out] out 与输入等长的输出设备缓冲。
     * @pre 输入输出存储在当前设备，且在执行完成前有效。
     * @note 本函数无返回值。
     *
     * @code{.cpp}
     * convert(count, source, destination);
     * @endcode
     */
    template <ConversionElement A, ConversionElement B>
    void convert(std::size_t n, const A* in, B* out) {
        detail::convertNumeric(n, reinterpret_cast<const ConversionStorage<A>*>(in),
                               reinterpret_cast<ConversionStorage<B>*>(out));
    }

} // namespace emberfield::operators::aggregation
