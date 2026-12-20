/**
 * @file include/Core/Operators/Sparse/Aggregation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 AMG 稀疏图和层传输的 GPU 操作。
 *
 * @details 坐标编码与解包、匹配及成员表维护、粗层求解和层间传输分别提交到默认流。
 * 一般入口使用 256 线程块，粗层 LU 分解和三角求解使用一个 64 线程块。
 * 对工作量为零的调用跳过启动，保留输出及设备状态。调用方保证设备数组、工作区和状态字
 * 在执行期间有效，检查启动状态，并在主机回读前等待完成。同一默认流上的后续阶段可以按序消费结果。
 * 各入口借用的缓冲区须能由当前设备访问，容量满足参数布局，写入区与只读输入独立。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>

namespace emberfield::operators::aggregation {
    /// 供坐标排序和按键规约的无符号 64 位键。
    using Key = unsigned long long;
    /*!
     * @brief 把 CSR 条目映射为可排序的坐标键和值。
     *
     * @details 按原 CSR 槽写出待排序的坐标键和值。列字段的位宽 bits 由目标编号范围确定。
     *
     * @par 坐标相等时的处理
     * 非空 map 同时作用于原行号和列号。同一聚合内的细矩阵条目可能落到同一粗对角，
     * 两个聚合之间的多条细矩阵条目也可能合并为同一粗槽。每个原存储项仍写出一对键和值，
     * 调用方再排序并对同键求和，从而生成分片常量传输下的粗矩阵。
     * map 为空时，同一套排序和求和可用于整理无序或重复的 CSR 列。
     *
     * @param[in] n 原矩阵行数。
     * @param[in] rowOffsets 长度为 n+1 的原 CSR 偏移。
     * @param[in] columnIndices 原 CSR 列号。
     * @param[in] entries 与列号同序的系数。
     * @param[in] map 可空的细编号到聚合编号映射，覆盖全部行列索引。
     * @param[out] keys 按原 CSR 槽写出的坐标键。
     * @param[out] values 与键同序的原始数值。
     * @param[in] bits 目标列号所需位宽。
     * @pre bits 足以编码映射后的列号，键和值各能容纳原 CSR 的全部存储项。
     */
    void mapEntries(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                    Key* keys, double* values, int bits);

    /*!
     * @brief 解码排序规约后的条目并统计每行存储项数。
     *
     * @details 用于排序规约之后。调用方将计数清零，提交解包后再排他扫描。nnz 为零时跳过启动，清零及哨兵仍由调用者处理。
     *
     * @param[in] nnz 规约后的唯一条目数。
     * @param[in] keys 按行列顺序排列的唯一坐标键。
     * @param[in] v 与键同序的数值。
     * @param[in,out] counts 按行的零初始化计数区，额外扫描哨兵由上层保留为零。
     * @param[out] columnIndices 长度为 nnz 的设备列号。
     * @param[out] entries 长度为 nnz 的设备数值。
     * @param[in] bits 与编码时相同的列位宽。
     * @pre 计数数组已清零，编码所得的行号和列号在目标结构范围内。
     */
    void unpack(int nnz, const Key* keys, const double* v, int* counts, int* columnIndices, double* entries, int bits);

    /*!
     * @brief 提取行内非对角最大幅值并检查 AMG 所需的对角。
     *
     * @details 可选的 maximum 可直接交给 strength。先读回 bad 确认对角和数值合法，再依据这些幅值构造图。
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rowOffsets 已验证的 CSR 行偏移。
     * @param[in] columnIndices 已验证的列号。
     * @param[in] a CSR 系数。
     * @param[in,out] bad 预先清零的状态字，发现无效系数或对角时置 1。
     * @param[out] maximum 可空的 n 项行幅值输出。
     */
    void validate(int n, const int* rowOffsets, const int* columnIndices, const double* a, int* bad, double* maximum);

    /*!
     * @brief 分开记录 CSR 结构或数值错误与行内重排需求。
     *
     * @details 掩码 1 表示列重复或失序，掩码 2 表示结构越界或数值非有限。读取时优先处理掩码 2。n
     * 为零时跳过启动，空矩阵的结构契约由上层验证。
     *
     * @param[in] n 方阵阶数。
     * @param[in] nnz 已分配的有效条目数。
     * @param[in] rowOffsets 可访问的 n+1 项偏移，即使其中数值有误。
     * @param[in] columnIndices 可访问的 nnz 项列号。
     * @param[in] entries 可访问的 nnz 项系数。
     * @param[in,out] flags 预先清零的设备位掩码。
     * @pre 真实缓冲区至少具有上述容量。偏移及列号内容由本次设备检查验证。
     */
    void checkCanonical(int n, int nnz, const int* rowOffsets, const int* columnIndices, const double* entries,
                        int* flags);

    /*!
     * @brief 按行最大幅值筛选强连接，并为每个入选项生成双向边。
     *
     * @details 将行内相对强度达到阈值的非对角耦合转换为无向强连接的双向存储。
     *
     * @par 两次提交之间的容量契约
     * 每个通过阈值的非对角项贡献两个坐标，计数包含反向边及尚未合并的重复边。
     * 调用方对计数附加末尾零哨兵并做排他扫描。相邻偏移给出该行独占的写入区间，
     * 最后一个偏移给出原始键值数组容量。例如行计数为 4、2、0 时，扫描结果为 0、4、6，
     * 前两行分别写槽 0 到 3 和 4 到 5。计数、前缀和以及末偏移都须能用 int 表示。
     * 若阈值、行幅值或矩阵改变，应重新计数再填充。填充后按键取最大值，
     * 以便同一对顶点由两侧原始系数生成时仍只保留一对同权的有向边。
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
     * @pre 填充路径的计数扫描和输出容量与同一强度筛选配置一致。
     */
    void strength(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const double* maximum,
                  double threshold, Key* keys, double* weights, int* count, int bits);

    /*!
     * @brief 由未匹配顶点选择一个当前可用的最强邻点。
     *
     * @details 从本轮开始的配对表读取，按边权、确定性边优先级和邻点编号选择。调用方在同一默认流提交本轮
     * accept，使其读取完整提议。
     *
     * @param[in] n 细图顶点数。
     * @param[in] rowOffsets 强连接图行偏移。
     * @param[in] columnIndices 邻点编号。
     * @param[in] weights 与邻点同序的有限边权。
     * @param[in] mate 当前对称配对表，负值表示未配对。
     * @param[out] proposal 长度为 n 的目标提议表。
     */
    void propose(int n, const int* rowOffsets, const int* columnIndices, const double* weights, const int* mate,
                 int* proposal);

    /*!
     * @brief 接受同一轮中彼此指向的顶点对。
     *
     * @details 只接受双方同轮互选。结果可在同一默认流供下一轮 propose 使用，轮数由算法层决定。
     *
     * @param[in] n 顶点数。
     * @param[in] proposal 已完成的长度为 n 的提议表，目标为合法邻点或负值。
     * @param[in,out] mate 长度为 n 的配对表。
     */
    void accept(int n, const int* proposal, int* mate);

    /*!
     * @brief 标记初始聚合代表和末端扫描哨兵。
     *
     * @details 非空输入写 n+1 项，末项为零哨兵。调用方排他扫描后再提交 assign。空图不会写 flags[0]。
     *
     * @param[in] n 顶点数，启动范围覆盖 n+1 项。
     * @param[in] mate 对称配对表，负值表示单点。
     * @param[out] flags 长度为 n+1 的代表标记。
     */
    void roots(int n, const int* mate, int* flags);

    /*!
     * @brief 将单点与配对点映射到连续聚合编号。
     *
     * @details 读代表标记的排他前缀和，以单点自身或配对中较小端点定位连续编号。
     *
     * @param[in] n 顶点数。
     * @param[in] mate 与 roots 阶段一致的配对表。
     * @param[in] prefix 代表标志的排他前缀和。
     * @param[out] map 长度为 n 的细点到聚合映射。
     */
    void assign(int n, const int* mate, const int* prefix, int* map);

    /*!
     * @brief 原位复合两级编号映射。
     *
     * @details 复合细点映射与下一级映射。调用方维持第二映射只读，并保证所有旧编号均有效。
     *
     * @param[in] n 第一级映射长度。
     * @param[in,out] map 输入细编号到中间编号，输出细编号到目标编号。
     * @param[in] second 可覆盖全部中间编号的独立只读映射。
     */
    void compose(int n, int* map, const int* second);

    /*!
     * @brief 映射聚合间正权边以构造下一层强连接图。
     *
     * @details 在聚合映射给定后生成供下一层构图的坐标键和值。
     *
     * @par 粗图的结构边界
     * 只有端点映射到不同聚合的正权边参加计数。内部边在两次提交中均被剔除，
     * 因此填充位置始终是基于同一筛选条件的细行区间。计数输出按细行索引，
     * 键则编码粗行和粗列。上层以粗点数解包排序规约后的坐标，
     * 对落到同一粗边的细边取最大权值。调用方还须保证输出总数及扫描偏移可由 int 表示。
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
     * @pre 填充路径的输出空间与同一映射生成的计数和偏移相符。
     */
    void mapGraph(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                  int* offsets, Key* keys, double* values, int bits);

    /*!
     * @brief 把每个细节点登记到所属聚合的四槽成员区。
     *
     * @details 调用方先清零 sizes，并按每组四槽分配成员缓冲。原子分配槽位后的次序由线程执行决定，可在下一阶段排序。
     *
     * @param[in] n 细点数。
     * @param[in] map 长度为 n 的有效聚合编号表。
     * @param[in,out] sizes 已清零的聚合计数区。
     * @param[out] members 每个聚合四项的固定槽缓冲。
     * @pre 每组实际成员数不超过四，sizes 在登记前清零。
     */
    void slotMembers(int n, const int* map, int* sizes, int* members);

    /*!
     * @brief 原位排序每个聚合的有效成员槽。
     *
     * @details 每组有效成员前缀按细点号原位排序。调用方按序提交其后的吸收或压紧操作。
     *
     * @param[in] n 聚合数。
     * @param[in] sizes 每组有效成员数，范围为 0 到 4。
     * @param[in,out] members 每组四槽，写入只覆盖有效前缀。
     */
    void sortMembers(int n, const int* sizes, int* members);

    /*!
     * @brief 为单点聚合挑选仍有容量的相邻聚合。
     *
     * @details 读取轮开始时的 map 和 sizes，向大小为二或三的相邻聚合提议。同权选择较小目标号，空提议写 -1 和零。
     *
     * @param[in] n 细图点数。
     * @param[in] rowOffsets 强连接图行偏移。
     * @param[in] columnIndices 细邻点编号。
     * @param[in] weights 同序正边权。
     * @param[in] map 轮开始时的细点到聚合映射。
     * @param[in] sizes 每聚合的成员数。
     * @param[out] proposal 每细点的目标聚合或 -1。
     * @param[out] scores 每细点的选择分数。
     */
    void proposeAbsorption(int n, const int* rowOffsets, const int* columnIndices, const double* weights,
                           const int* map, const int* sizes, int* proposal, double* scores);

    /*!
     * @brief 在四成员容量内接受各目标聚合收到的最佳单点提议。
     *
     * @details 根据上一阶段生成的单点提议，从各目标聚合的角度决定接收结果。
     *
     * @par 一轮吸收的读写顺序
     * 先以当前映射构造大小和排序后的四槽成员表，再提交 proposeAbsorption，
     * 使每个单点最多向一个目标提议。将当前映射复制到 nextMap 后提交本入口。
     * 目标聚合通过其成员的邻接行查找提议者，因此要求输入图双向可达。
     * 大小为二或三的目标分别至多接收两点或一点。同一单点即使被多个目标成员看到，
     * 也只占目标容量一次。未获接收的点保留复制进去的旧编号。
     * 后续轮次须先以 nextMap 重建大小及成员，才能依据更新后的容量生成下一轮提议。
     *
     * @param[in] coarse 聚合编号范围。
     * @param[in] rowOffsets 对称细图的 CSR 行偏移。
     * @param[in] columnIndices 细邻点号。
     * @param[in] sizes 轮开始时的成员数。
     * @param[in] members 按每组四槽保存的旧成员表。
     * @param[in] proposal 已完成的每细点目标提议。
     * @param[in] scores 与提议同序的得分。
     * @param[in,out] nextMap 预先复制旧映射的独立目标数组。
     * @pre 图对称，提议、旧成员表与旧映射来自同一轮，输出映射独立。
     */
    void acceptAbsorption(int coarse, const int* rowOffsets, const int* columnIndices, const int* sizes,
                          const int* members, const int* proposal, const double* scores, int* nextMap);

    /*!
     * @brief 标记吸收后仍有成员的聚合。
     *
     * @details 非空聚合写 1，空聚合写 0，末项写零哨兵。非空输入启动覆盖 n+1 项，空输入保留输出。
     *
     * @param[in] n 压缩前聚合编号范围，启动覆盖 n+1 项。
     * @param[in] sizes 当前每组成员数。
     * @param[out] flags 长度为 n+1 的非空标记。
     */
    void occupied(int n, const int* sizes, int* flags);

    /*!
     * @brief 把各聚合的固定四槽成员压紧为 CSR 风格的列表。
     *
     * @details 借用已扫描的成员行偏移，将固定四槽内容压紧，用于粗层限制。若启用直方图，统计开始前由调用方清零。
     *
     * @param[in] coarse 聚合数。
     * @param[in] sizes 每组成员数，范围 0 到 4。
     * @param[in] slots 每组四槽的成员表。
     * @param[in] offsets 从成员数扫描得到的行偏移。
     * @param[out] out 连续成员列表。
     * @param[in,out] histogram 可空的四项直方图，统计前由调用方清零。
     * @pre sizes 和 offsets 基于同一成员表，启用直方图时至少提供四个计数槽。
     */
    void packMembers(int coarse, const int* sizes, const int* slots, const int* offsets, int* out, int* histogram);

    /*!
     * @brief 用单线程块计算设备粗层矩阵的带部分主元 LU 分解。
     *
     * @details 固定使用一个 64 线程块。调用方保证 1 ≤ n ≤ 64，并在消费输出前检查设备执行状态及
     * bad。设备核在非空分解开始时初始化 bad。
     *
     * @par 因子布局和主元状态
     * 输出是连续的 n×n 行主序矩阵，严格下三角保存 L 的倍乘系数，L 的单位对角隐含。
     * 对角及上三角保存 U。pivots[k] 表示第 k 步交换的行，三角求解依次重演这些交换。
     * 选主元时以原矩阵全局最大绝对值为尺度，非有限主元或幅值不超过
     * 64 倍双精度机器 epsilon 乘该尺度时失败。
     * 提交出现 CUDA 错误或 bad 非零时，该批次的主元表或因子可能只写了一部分。
     * 设备因子缓冲占 n² 个 double，主元缓冲占 n 个 int。
     *
     * @param[in] n 矩阵阶数，范围 1 到 64。
     * @param[in] rowOffsets 规范 CSR 行偏移。
     * @param[in] columnIndices 合法且行内严格升序的列号。
     * @param[in] a 原矩阵系数。
     * @param[out] lu 容纳 n*n 项的行主序因子。
     * @param[out] pivots n 项逐步行交换表。
     * @param[out] bad 单个设备状态字，零为成功。
     * @pre 输入为已验证的规范方阵，因子与主元缓冲独立。
     */
    void factor(int n, const int* rowOffsets, const int* columnIndices, const double* a, double* lu, int* pivots,
                int* bad);

    /*!
     * @brief 使用设备粗层 LU 因子完成置换、前代和回代。
     *
     * @details 单精度及双精度向量共用同一种双精度因子布局。每次求解固定使用一个 64 线程块。
     *
     * @par 执行前后
     * 使用已通过 factor 状态检查的结果。设备先将右端复制到双精度共享数组，
     * 然后重演主元交换，求解单位下三角系统和上三角系统，最后将解写回 x。
     * 多个右端可依次借用同一份只读因子。接口没有设备数值标志，
     * 需要判断最终解是否有限时，调用者可在同一执行序列接续向量检查。
     *
     * @param[in] n 已分解粗矩阵的阶数。
     * @param[in] lu 行主序 LU 因子。
     * @param[in] pivots 分解生成的逐步行交换表。
     * @param[in] b 长度为 n 的设备右端。
     * @param[out] x 长度为 n 的设备解。
     * @pre 使用同一次成功分解得到的因子和主元表，阶数在 1 至 64 之间。
     */
    void triangular(int n, const double* lu, const int* pivots, const float* b, float* x);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see triangular(int, const double*, const int*, const float*, float*)
     */
    void triangular(int n, const double* lu, const int* pivots, const double* b, double* x);

    /*!
     * @brief 以聚合成员为组执行 Pᵀ 限制。
     *
     * @details 每粗点按压紧成员表求细分量之和。分片常量传输中每个成员权重为 1，因此无需除以聚合大小。
     *
     * @param[in] n 粗聚合数。
     * @param[in] rowOffsets 长度为 n+1 的成员列表偏移。
     * @param[in] members 按聚合压紧的细点索引。
     * @param[in] fine 细网格输入向量。
     * @param[out] coarse 长度为 n 的粗网格结果。
     */
    void restrictKernel(int n, const int* rowOffsets, const int* members, const float* fine, float* coarse);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see restrictKernel(int, const int*, const int*, const float*, float*)
     */
    void restrictKernel(int n, const int* rowOffsets, const int* members, const double* fine, double* coarse);

    /*!
     * @brief 将粗网格修正按聚合映射累加回细向量。
     *
     * @details 按细到粗映射将粗修正原位累加到细解。多个细点可读同一粗值，写入位置各自独立。
     *
     * @param[in] n 细自由度数。
     * @param[in] map 长度为 n 的细点到粗聚合映射。
     * @param[in] coarse 粗层修正。
     * @param[in,out] fine 进入时保存当前解，退出时含延拓增量。
     */
    void prolongKernel(int n, const int* map, const float* coarse, float* fine);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see prolongKernel(int, const int*, const float*, float*)
     */
    void prolongKernel(int n, const int* map, const double* coarse, double* fine);

    /**
     * @namespace emberfield::operators::aggregation::detail
     * @brief 提供固定源类型和目标类型组合的设备转换派发。
     */
    namespace detail {
        /// @name 数值转换的类型派发
        /// convert 按固定存储类型选择下列重载。所有重载使用相同的元素布局和默认流。
        /// n 为元素数，in 和 out 分别为不重叠的设备源和目标。调用方保证目标类型的值域。
        /// @{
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
        /// @}
    } // namespace detail
    /// 支持设备派发的浮点值和有符号 CSR 结构索引。
    template <class T>
    concept ConversionElement = linalg::Scalar<T> || CsrIndex<T>;

    /// 将结构索引映射到等宽的固定整数表示，保留浮点元素类型。
    template <ConversionElement T>
    using ConversionStorage =
        std::conditional_t<CsrIndex<T>, std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>, T>;

    /*!
     * @brief 逐项将设备数组转换为目标元素类型。
     *
     * @details 结构索引按宽度映射到固定的 32 位或 64
     * 位有符号类型，浮点精度直接派发。调用者在转换前保证输入可按目标类型转换，并在完成后使用结果。
     *
     * @tparam A 满足 ConversionElement 的输入类型。
     * @tparam B 满足 ConversionElement 的输出类型。
     * @param[in] n 待转换条目数。
     * @param[in] in 长度为 n 的设备输入。
     * @param[out] out 长度为 n 的设备输出。
     * @pre 输入输出位于当前设备，容量均至少为 n 项且存储互不交叠。
     *
     * @code{.cpp}
     * // source 与 output 分别为设备端 int32_t 输入与 int64_t 输出。
     * convert(n, source, output);
     * const auto launch = cudaGetLastError();
     * const auto completion = launch == cudaSuccess ? cudaStreamSynchronize(nullptr) : launch;
     * @endcode
     */
    template <ConversionElement A, ConversionElement B>
    void convert(std::size_t n, const A* in, B* out) {
        detail::convertNumeric(n, reinterpret_cast<const ConversionStorage<A>*>(in),
                               reinterpret_cast<ConversionStorage<B>*>(out));
    }

} // namespace emberfield::operators::aggregation
