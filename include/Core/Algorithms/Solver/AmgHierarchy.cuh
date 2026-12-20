/**
 * @file include/Core/Algorithms/Solver/AmgHierarchy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 GPU 聚合多重网格的单层粗化、细粗传输与粗层直接求解。
 *
 * @details Core 用规范 CSR 表达层矩阵。粗化先筛选强连接，再构造聚合及 Galerkin 粗矩阵，
 * 并以 CoarseningStep 报告是否可以继续。限制和延拓直接使用聚合编号与成员表。
 * 小规模粗层的分解与求解分别调用，使同一因子可服务多个右端。
 *
 * AggregationWorkspace 由调用方持有并可跨层借用。返回的矩阵、传输表和因子各自拥有其缓冲区，
 * 可以交给 Backend 保存。多层循环的访问顺序由 executeCycle 表达。
 *
 * 构建时，调用方先规范化输入并检查层矩阵。每次粗化成功后，将传输表与当前层关联，
 * 并以返回的粗矩阵继续。停止时保留当前矩阵作为末层。应用时，传输表把原右端或残差
 * 限制到粗层，再把粗解累加到细层近似解。用于粗化的强图和匹配缓存至此可以释放。
 *
 * @see emberfield::algorithms::multigrid::coarsenLevel
 * @see emberfield::algorithms::multigrid::executeCycle
 */
#pragma once
#include <Core/Algorithms/Solver/Aggregation.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Sparse/Aggregation.cuh>
#include <Core/Operators/Sparse/CsrFactory.cuh>
#include <array>
#include <climits>
#include <memory>
#include <stdexcept>

namespace emberfield::algorithms::multigrid {
    /**
     * @struct emberfield::algorithms::multigrid::AggregateTransfer
     * @brief 拥有分片常数延拓所需的细粗编号和有序成员表。
     *
     * @details 每个细点属于唯一的聚合。设 m(i) 为 aggregate_[i]，则延拓矩阵 P 的第 i 行
     * 在第 m(i) 列取 1。限制采用 P 的转置，按聚合成员逐项求和。Galerkin 粗化用同一编号
     * 映射细矩阵的行列，三种操作因此使用一致的粗点身份。
     *
     * @par 布局与不变量
     * 三个设备数组属于同一设备。aggregate_ 和 members_ 的长度均为 fineRows_。
     * offsets_ 长度为 coarseRows_ + 1，首元素为零，末元素为 fineRows_。
     * 第 j 组的成员位于 [offsets_[j], offsets_[j+1])，按细层行号排序，组内包含一至四个点。
     * histogram_ 在主机上记录对应大小的聚合数，其总和等于 coarseRows_。
     *
     * @par 编号、成员与向量运算示例
     * 设五个细点被分成三组 {0, 2}、{1} 和 {3, 4}，则映射为 [0, 1, 0, 2, 2]，
     * 偏移为 [0, 2, 3, 5]，成员为 [0, 2, 1, 3, 4]，直方图为 [1, 2, 0, 0]。
     * 限制细层向量 [1, 2, 3, 4, 5] 得到 [4, 2, 9]。若粗层校正是 [10, 20, 30]，
     * 延拓时向细层解分别累加 [10, 20, 10, 30, 30]。限制按组求和，组大小不会成为权重。
     *
     * 设 n 为细点数、g 为粗点数。设备索引数组共保存 2n + g + 1 个整数。
     * 计算限制和延拓时可直接使用这三份索引，因此循环无需存储显式的延拓矩阵。
     *
     * @par 生命周期
     * buildAggregates 返回独立拥有的传输表。临时排序工作区销毁后仍可使用返回的传输表。
     * 消费接口只借用该对象。调用方须使数组、编号及维度保持一致，并让它们在相应操作完成前有效。
     *
     * @par 使用示例
     * 以下向量与传输表同设备且使用独立的全局存储，长度分别与细层、粗层匹配。
     * @code{.cpp}
     * const auto transfer = buildAggregates(graph, 8, true, resources);
     * restrictAggregates(transfer, fineResidual, coarseRhs);
     * // 调用方先由 coarseRhs 求得 coarseCorrection。
     * prolongAggregates(transfer, coarseCorrection, fineSolution);
     * @endcode
     *
     * @see emberfield::algorithms::multigrid::buildAggregates
     * @see emberfield::algorithms::multigrid::galerkin
     */
    struct AggregateTransfer {
        CudaBuffer<int> aggregate_, //!< 从细层到聚集体的映射。
            offsets_, //!< 各聚集体在成员数组的偏移。
            members_; //!< 按聚集体分组的细层成员。
        int fineRows_{}, //!< 细层矩阵行数。
            coarseRows_{}; //!< 粗层矩阵行数。
        std::array<int, 4> histogram_{}; //!< 一到四点聚合数。
    };

    /**
     * @struct emberfield::algorithms::multigrid::CoarseFactor
     * @brief 持有至多 64 阶粗层的设备 LU 因子与主元表。
     *
     * @details lu_ 以 double 保存行主序稠密因子，含下三角乘子与上三角系数。
     * pivots_ 按消元步存储行交换，长度为 rows_。二者由同一粗矩阵生成并位于同一设备。
     * factored_ 为真时可重复用于求解。分解标记奇异时 singular_ 为真，此时因子缓冲区可能
     * 只写入了部分结果。默认构造时两个标志均为假。
     *
     * @par 使用示例
     * coarseMatrix 是 1 至 64 阶的规范 CSR 方阵，rhs 和 x 是对应的全局存储粗层向量。
     * @code{.cpp}
     * const auto factor = factorCoarse(coarseMatrix);
     * if (factor.factored_) {
     *     solveCoarse(factor, rhs, x);
     * } else {
     *     // 由调用方选用已准备的粗层回退动作。
     * }
     * @endcode
     *
     * @see emberfield::algorithms::multigrid::factorCoarse
     * @see emberfield::algorithms::multigrid::solveCoarse
     */
    struct CoarseFactor {
        CudaBuffer<double> lu_; //!< 最多 64 阶稠密 LU，以 double 累积。
        CudaBuffer<int> pivots_; //!< 逐步行交换主元。
        bool factored_{false}, //!< 粗层因子是否已生成。
            singular_{false}; //!< 粗层矩阵是否已被判为奇异。
        int rows_{}; //!< 因子维度。
    };

    /**
     * @class emberfield::algorithms::multigrid::AggregationWorkspace
     * @brief 拥有可跨层复用的 GPU 聚合临时存储。
     *
     * @details 构造绑定当前 CUDA 设备。坐标排序、归并、前缀扫描和匹配使用内部缓冲区，
     * 根据实际输入规模扩充。紧凑键选项使坐标排序按行数选择列编号所需的位数，并允许复用部分
     * 输入缓冲区。默认布局为列编号预留 32 位。
     *
     * @par 各阶段如何使用缓存
     * 规范化与 Galerkin 复用坐标键、排序后的键值对、按键归并和行偏移构建所需的数组。
     * 强图额外使用行最大幅值及候选边计数。匹配与吸收则复用配对编号、提议、成员槽及扫描空间。
     * 缓冲区按需求增长。本次处理的小层可以沿用较大层已经预留的容量，工作区消耗因而取决于
     * 各阶段达到过的容量。紧凑键模式可以在排序完成后把归并结果写回排序前的键值存储。
     *
     * 各构建阶段按需把计数或状态标量取回主机，以确定后续分配大小或停止条件。返回的 CSR 和
     * 传输数组由各自的对象拥有，它们不引用这些临时数据。
     *
     * @par 所有权与复用
     * 调用方按顺序借出同一实例构建各层。矩阵、强图和传输表的输出独立拥有自己的存储，
     * 释放工作区后仍然有效。工作区的临时结果可以被随后任一步覆盖，各算法自行初始化所需数据。
     * 对象禁止复制和移动，其析构释放内部缓存。
     *
     * @par 使用示例
     * nativeMatrix 是当前设备上的原生 CSR。调用方持有矩阵和传输数组，并用同一工作区
     * 构建全部层次。若验证失败，异常交给调用方处理；检测到正常停止时，保留最后一层。
     * @code{.cpp}
     * std::vector<CsrMatrix<double>> matrices;
     * std::vector<AggregateTransfer> transfers;
     * {
     *     AggregationWorkspace resources(true);
     *     matrices.push_back(canonicalize(nativeMatrix, resources));
     *     for (int depth = 0; ; ++depth) {
     *         const auto& matrix = matrices.back();
     *         validateLevel(matrix, resources);
     *         auto step = coarsenLevel(matrix, depth, 20, 64, 0.25, 8, true, resources);
     *         if (step.stop_ != CoarseningStop::None) {
     *             const auto* reason = stopReason(step.stop_);
     *             // 将 reason 交给调用方的诊断逻辑。
     *             break;
     *         }
     *         transfers.push_back(std::move(step.transfer_));
     *         matrices.push_back(std::move(step.coarse_));
     *     }
     * }
     * // 工作区已释放，transfers[i] 仍可在 matrices[i] 与 matrices[i+1] 之间使用。
     * @endcode
     *
     * @see emberfield::algorithms::multigrid::coarsenLevel
     */
    class AggregationWorkspace {
    public:
        /*!
         * @brief 为 AMG 粗化过程创建与当前设备绑定的复用工作区。
         *
         * @details 记录设备及坐标排序键的选择。后续规范化、强连接和聚合步骤借用该对象，必要时扩充各自的设备临时数组。
         *
         * 工作区不接管源矩阵、输出层次及传输表。调用方在构建期间保持实例位于创建时的设备，并串行执行借用该实例的计算。
         *
         * @param[in] compactKeys 是否优先使用紧凑排序键布局。
         * @pre 当前 CUDA 设备可用。
         *
         * @code{.cpp}
         * AggregationWorkspace workspace(true);
         * const auto matrix = canonicalize(input, workspace);
         * @endcode
         */
        explicit AggregationWorkspace(bool compactKeys);
        /*!
         * @brief 释放工作区持有的设备临时缓冲。
         * @pre 所有使用工作区的计算均已完成。
         */
        ~AggregationWorkspace();
        /*!
         * @brief 禁止复制独占工作区。
         */
        AggregationWorkspace(const AggregationWorkspace&) = delete;
        /*!
         * @brief 禁止通过复制赋值共享可写缓存。
         */
        AggregationWorkspace& operator=(const AggregationWorkspace&) = delete;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_; //!< 持有绑定设备及各阶段的可写临时缓冲。
        friend CsrMatrix<double> canonicalize(const CsrMatrix<double>& a, AggregationWorkspace& resources);
        friend void validateLevel(const CsrMatrix<double>& a, AggregationWorkspace& resources);
        friend CsrMatrix<double> buildStrengthGraph(const CsrMatrix<double>& a, double threshold,
                                                    AggregationWorkspace& resources);
        friend AggregateTransfer buildAggregates(const CsrMatrix<double>& graph, int rounds, bool absorbSingletons,
                                                 AggregationWorkspace& resources);
        friend CsrMatrix<double> galerkin(const CsrMatrix<double>& a, const AggregateTransfer& transfer,
                                          AggregationWorkspace& resources);
    };

    /*!
     * @brief 将输入转换为按行有序且坐标唯一的设备 CSR 方阵。
     *
     * @details 先在工作区所属设备检查形状、索引范围、结构及系数有限性。用设备标志区分
     * 已规范、可规范化与无效输入。已规范时返回矩阵副本。存在无序列号或重复位置时，
     * 将条目投影为坐标键，排序后对相同坐标求和，再生成行偏移和有序列号。
     * 本阶段输出可用于下一步对角校验。合并后仍可能出现零对角或溢出，须调用 validateLevel。
     *
     * @par 坐标压缩与显式零
     * 对同一行内的每组重复列号求和。例如第 i 行的列号 [3, 1, 3] 对应系数
     * [2, 5, -2] 时，归并后列号为 [1, 3]，系数为 [5, 0]。结构里仍有列 3 的条目。
     * 主机读回归并后的唯一项数后，按准确大小分配结果，再统计各行条目并做排他前缀和。
     * 对 n 行、m 个存储条目，结构扫描读取 O(n+m) 个位置。走排序路径时另需排序和归并
     * m 个键值对，工作区容量随输入规模增长。
     *
     * @param[in] a 使用 double 系数和 32 位索引的输入，非空方阵，行数小于 INT_MAX，
     * 存储条目数至多为 INT_MAX / 2。
     * @param[in,out] resources 在输入设备上创建的聚合工作区，会更新排序和归并缓存。
     * @pre CSR 数组可由输入设备读取，调用方已同步外部写入。
     * @return 独立拥有存储的规范 CSR，生命周期独立于输入和工作区。
     * @throws std::invalid_argument 输入形状、索引容量、设备、结构或有限性不符。
     * @throws CudaError 设备操作失败，临时缓存可能已改写。
     * @see emberfield::algorithms::multigrid::validateLevel
     */
    CsrMatrix<double> canonicalize(const CsrMatrix<double>& a, AggregationWorkspace& resources);
    /*!
     * @brief 检查规范层矩阵的系数、对角以及对角倒数。
     *
     * @details 在工作区设备上清空错误标志，逐行检查有限系数及有效对角，同时计算每行
     * 非对角项的最大绝对值。主机读回错误标志后决定是否返回。输入矩阵保持只读。
     * 设 n 为行数、m 为 CSR 条目数，检查扫描 O(n+m) 个位置并占用 n 个行强度项。
     *
     * @par 校验范围
     * 每行需要存在对角条目，其值非零且倒数有限。负对角本身可以通过此检查，
     * 因此 PCG 所需的对称正定性仍由调用方保证。规范化阶段检查 CSR 结构，
     * 本函数读取规范的行偏移和列号，调用方应先建立该结构再检查当前层数值。
     * 如果后续把层矩阵从 double 转成 float，还须在使用精度中检查逆对角。
     *
     * @param[in] a 已规范化的非空设备 CSR 方阵。
     * @param[in,out] resources 同设备工作区。此调用覆盖行强度数据与错误标志。
     * @pre 矩阵的数组、尺寸和设备对应同一有效 CSR。
     * @throws std::invalid_argument 矩阵缺少对角、对角为零，或存在非有限系数或倒数。
     * @throws CudaError CUDA 操作失败。
     * @see emberfield::algorithms::multigrid::canonicalize
     */
    void validateLevel(const CsrMatrix<double>& a, AggregationWorkspace& resources);
    /*!
     * @brief 为一层矩阵生成对称、无自环的正权强连接图。
     *
     * @details 先检查阈值及层矩阵，得到每行非对角项的最大绝对值。用行内最大值归一化
     * 候选连接，筛选正权强边。设备先统计双向候选边并扫描得到偏移，再填充两种方向的坐标。
     * 同一坐标的候选按最大权合并，最后按行输出结构唯一且有序的 CSR。
     *
     * @par 行阈值与双向权重
     * 对第 i 行记 @f$d_i=\max_{j\ne i}|a_{ij}|@f$。当 @f$d_i>0@f$ 时，
     * 非对角项按 @f$|a_{ij}|/d_i@f$ 计算候选权重。权重须为正并达到阈值。
     * 一条候选同时贡献给 (i,j) 与 (j,i)，两行都产生候选时取较大的权重。
     * 例如同一对行归一化后分别得到 0.2 和 0.8，阈值取 0.5 时，两个方向在输出图中
     * 均为 0.8。阈值为零时仍只保留正权连接，阈值为一时保留达到行最大幅值的连接。
     *
     * @par 空图与存储
     * 无有效边时图仍保留原矩阵阶数。coarsenLevel 检查图的存储条目数，并在空图时停止。
     * 设 m 为输入 CSR 条目数，双向展开的候选条目至多为 2m。排序、扫描和归并缓存可供后续层借用，
     * 返回图拥有独立存储。
     *
     * @param[in] a 规范、有限且具有有效对角的非空方阵。
     * @param[in] threshold 有限的相对阈值，取闭区间 [0, 1]。
     * @param[in,out] resources 同设备聚合工作区，接收行强度及排序中间数据。
     * @pre 矩阵为有效设备 CSR，位于工作区所属设备。
     * @return 双向对称的强图，列顺序规范，同一坐标只保留一个正权。
     * @throws std::invalid_argument 阈值或层矩阵的数值条件不合法。
     * @throws std::overflow_error 输入条目数超过双向展开允许的 32 位容量。
     * @throws CudaError CUDA 操作失败。
     * @see emberfield::algorithms::multigrid::buildAggregates
     */
    CsrMatrix<double> buildStrengthGraph(const CsrMatrix<double>& a, double threshold, AggregationWorkspace& resources);
    /*!
     * @brief 通过两个匹配阶段及可选单点吸收构建聚合传输表。
     *
     * @details 第一阶段在细点图上执行同步互选匹配，将形成的配对与未匹配点压缩为连续编号。
     * 随后按此编号收缩图，在收缩图上再次匹配。组合两次映射后，每个聚合至多含四个原始细点。
     *
     * @par 同步匹配与图收缩
     * 每轮未匹配点先在仍未匹配的正权邻点中选择提议，再接受互相提议的边。
     * 首阶段的配对与未匹配点连续编号。收缩图时删除组内边，对具有相同新端点的平行边
     * 取最大权，再对收缩图执行第二阶段。两次配对最多把四个原细点合进一组。
     * 设细图有 n 个点、m 个存储边，单轮提议与接受扫描至多 O(n+m) 个位置。
     * 该估计只计匹配轮次，收缩图时还需对映射后的边排序并归并。
     *
     * @par 单点吸收与输出
     * 启用吸收时执行两轮基于快照的提议与接受。目标聚合受剩余容量约束，同一轮不使用尚未
     * 提交的映射进行级联吸收。随后压缩空聚合，按组生成稳定有序的成员表，并将大小直方图读回主机。
     * 返回结果拥有成员数组与细粗编号。工作区可继续承担粗矩阵的组装，不依赖本次匹配缓存保留原值。
     *
     * 单点只向当前含两个或三个成员的相邻聚合提议，优先选边权较大的目标，权重相等时选编号较小者。
     * 目标对多个来源按提议权重降序和细点编号升序接受，最多接收四减去当前成员数的来源。
     * 两轮完成后重编号，保证空聚合不占据传输表中的粗层行。
     *
     * @param[in] graph buildStrengthGraph 生成的对称正权 CSR 图，行数为正。
     * @param[in] rounds 每个匹配阶段的同步轮数，取 1 至 8。
     * @param[in] absorbSingletons 是否执行两轮单点吸收。
     * @param[in,out] resources 同设备的匹配、扫描与排序工作区。
     * @pre 图结构和索引容量合法，调用方对工作区串行访问。
     * @return 聚合编号、成员偏移、成员序列和四种大小的计数。
     * @throws std::invalid_argument 阶数为零或匹配轮数越界。
     * @throws CudaError CUDA 操作失败，工作区可能已更新。
     * @see emberfield::algorithms::multigrid::AggregateTransfer
     */
    AggregateTransfer buildAggregates(const CsrMatrix<double>& graph, int rounds, bool absorbSingletons,
                                      AggregationWorkspace& resources);
    /*!
     * @brief 将同一聚合对之间的细层系数累加成 Galerkin 粗矩阵。
     *
     * @details 设 m(i) 为细点 i 所属粗点，细层系数 A(i,j) 贡献到粗坐标 (m(i),m(j))。
     * 按粗坐标排序后，对重复坐标求和并构造新 CSR。这一方式直接得到 PᵀAP，P 是传输表所表达的
     * 分片常数延拓，无需构造显式的 P。每个输入位置贡献一次，输出存储条目数至多等于输入条目数。
     *
     * @par 系数累加示例
     * 若细点 0 和 1 属于粗点 0，细点 2 属于粗点 1，则粗矩阵 (0,1) 的系数为
     * @f$a_{02}+a_{12}@f$，粗对角 (0,0) 为 @f$a_{00}+a_{01}+a_{10}+a_{11}@f$。
     * 强图只决定聚合编号，这里映射的是完整的细层 CSR，包括未入强图的弱连接。
     * 相消得到的零会作为显式条目保留。下一层准备时应检查对角和系数有限性，
     * 因为累加可能产生零对角或非有限值。
     *
     * @param[in] a 与传输表同源的规范细层方阵。
     * @param[in] transfer 细点到粗点的有效映射，所有粗编号在 [0, coarseRows_)。
     * @param[in,out] resources 同设备坐标、排序和归并工作区。
     * @pre 输入矩阵和传输表都存放在工作区所属设备，调用方保证映射有效。
     * @return 独立拥有的粗层 CSR，可作为下一次层检查的输入。
     * @throws std::invalid_argument 细层行数与映射不符，或粗层阶数小于一。
     * @throws CudaError CUDA 操作失败。
     * @see emberfield::algorithms::multigrid::validateLevel
     */
    CsrMatrix<double> galerkin(const CsrMatrix<double>& a, const AggregateTransfer& transfer,
                               AggregationWorkspace& resources);

    /**
     * @enum CoarseningStop
     * @brief 指示单层粗化是否生成下一层以及提前终止的原因。
     *
     * @see emberfield::algorithms::multigrid::CoarseningStep
     */
    enum class CoarseningStop {
        None, //!< 已生成严格收缩的下一层。
        CoarseSize, //!< 当前阶数已达到粗层目标。
        LevelLimit, //!< 当前层已用尽层数预算。
        EmptyGraph, //!< 当前层没有有效强连接。
        NoContraction //!< 聚合后粗点数未减少。
    };

    /**
     * @struct emberfield::algorithms::multigrid::CoarseningStep
     * @brief 保存一次粗化的结果和控制层次构建所需的停止状态。
     *
     * @details coarsenLevel 返回 None 时，coarse_ 与 transfer_ 是同源的下一层资源。
     * 调用方可移动二者，分别用于下一层矩阵和当前层到下一层的传输。
     * NoContraction 时可能已有传输表，此时当前矩阵仍是末层，coarse_ 尚未生成。
     * 空图、尺寸目标和层数上限路径都在生成可用传输前终止。
     *
     * @par 使用示例
     * @code{.cpp}
     * auto step = coarsenLevel(level, depth, maxLevels, 64, 0.25, 8, true, resources);
     * if (step.stop_ == CoarseningStop::None) {
     *     auto transfer = std::move(step.transfer_);
     *     auto nextMatrix = std::move(step.coarse_);
     *     // 在当前层保存 transfer，用 nextMatrix 准备下一层。
     * }
     * @endcode
     * @see emberfield::algorithms::multigrid::coarsenLevel
     */
    struct CoarseningStep {
        AggregateTransfer transfer_; //!< 本次构建的细粗传输表。
        CsrMatrix<double> coarse_; //!< 成功粗化时得到的下一层矩阵。
        CoarseningStop stop_{CoarseningStop::None}; //!< 单层粗化的结果或停止原因。
    };

    /*!
     * @brief 尝试构造一个阶数严格缩小的下一层。
     *
     * @details 首先比较当前阶数与目标值，再检查当前层是否达到层数上限。两项同时成立时记录
     * 尺寸原因。若仍可继续，则构造双向强图，空图立即停止。对有边的图建立聚合，
     * 粗点数小于细点数时才组装 Galerkin 粗矩阵，否则保留本层为末层。
     *
     * @par 资源与结果
     * 调用方负责保存成功返回的转移和粗矩阵。函数可创建调用期间的强图，排序及匹配等临时数组
     * 由借入的工作区承载。返回停止状态时仍可能已有中间结果。只有 None 对应完整下一层。
     * 设备异常向调用方传播，借入的临时缓冲区可能已被写入。
     *
     * @par 停止原因的优先级
     * 对目标阶数为 64、层数上限为 4 的调用，第 4 层的层号是 3。若它恰好有 64 行，
     * 返回 CoarseSize。若它有 65 行，则返回 LevelLimit。两条路径均不构图。
     * 在层数预算内，空强图返回 EmptyGraph。有边但聚合无法减少点数时返回 NoContraction，
     * 可用已有传输表诊断匹配结果，层次构建在当前层结束。
     *
     * @param[in] matrix 同设备且通过层检查的规范非空方阵。
     * @param[in] depth 当前层号，从零开始。
     * @param[in] maxLevels 允许的层数，包含首层，须大于 depth。
     * @param[in] coarseRows 粗层目标阶数，须为正。
     * @param[in] strengthThreshold 有限的相对强连接阈值，取 [0, 1]。
     * @param[in] matchingRounds 每阶段同步匹配轮数，取 1 至 8。
     * @param[in] absorbSingletons 是否尝试吸收单点。
     * @param[in,out] resources 各层顺序借用的同设备聚合工作区。
     * @pre 调用方校验层号、层数及目标。提前停止路径不调用强图或匹配步骤检查其参数。
     * @return 拥有下一层资源或记录停止原因的对象。
     * @throws std::invalid_argument 执行粗化时检测到无效阈值、矩阵、轮数或传输尺寸。
     * @throws CudaError 执行设备运算失败。
     * @see emberfield::algorithms::multigrid::CoarseningStep
     */
    CoarseningStep coarsenLevel(const CsrMatrix<double>& matrix, int depth, int maxLevels, int coarseRows,
                                double strengthThreshold, int matchingRounds, bool absorbSingletons,
                                AggregationWorkspace& resources);
    /*!
     * @brief 取得粗化停止状态的日志名称。
     *
     * @param[in] stop 单层粗化结果中的状态。
     * @return 静态存储的英文字符串。None 或未识别的枚举值返回空字符串。
     */
    const char* stopReason(CoarseningStop stop);
    /*!
     * @brief 对小规模设备 CSR 方阵执行部分主元 LU 分解。
     *
     * @details 在矩阵设备上为 n² 个 double 因子和 n 个主元编号分配空间。
     * 设备分解将 CSR 展开为稠密矩阵，逐步按当前列绝对值选择主元，交换行后消元。
     * 相对矩阵最大绝对值的主元阈值为 64 倍 double 机器精度。主机读回标志，
     * 由 factored_ 与 singular_ 表达分解是否可用。
     *
     * @par 成本与失败边界
     * 对 n 阶粗矩阵，稠密分解的计算量为 O(n³)，持久化因子占 O(n²) 空间。
     * 遇到过小或无效主元时返回奇异状态，调用方可选择粗层回退动作。
     * 成功因子可反复使用，函数结束恢复进入前的 CUDA 设备。
     *
     * @par 因子布局与精度
     * 因子与原 CSR 各自持有存储。稠密因子按行主序组织，下三角存消元乘子，单位对角省略，
     * 上三角存 U。主元表记录每一步交换到当前行的行号。分解阈值以原粗矩阵中最大系数
     * 幅值为尺度，后续解方程必须按分解时的顺序对右端施加行交换。因子与主元同处设备，
     * 返回前只需取回一个判定分解可用性的状态量。
     *
     * @param[in] a 阶数在 1 至 64 的规范非空 CSR 方阵，设备数组须可读。
     * @return 持有因子缓冲、主元表、阶数和分解标志的对象。
     * @throws std::invalid_argument 阶数越界或矩阵不是方阵。
     * @throws CudaError CUDA 操作失败。
     * @see emberfield::algorithms::multigrid::solveCoarse
     */
    CoarseFactor factorCoarse(const CsrMatrix<double>& a);

    namespace hierarchy_detail {
        /*!
         * @brief 将失败的 CUDA 状态转换为带操作名称的异常。
         * @param[in] status 本次 CUDA 调用返回的状态。
         * @param[in] operation 用于诊断的操作名称。
         * @throws CudaError status 不等于 cudaSuccess。
         */
        inline void checkCuda(cudaError_t status, const char* operation) {
            if (status != cudaSuccess) {
                throw CudaError(status, operation);
            }
        }
    } // namespace hierarchy_detail

    /*!
     * @brief 检查细层与粗层向量能否借用同一传输表。
     * @tparam T 两个向量共同使用的实数精度。
     * @param[in] t 提供细粗维度及设备标识的传输表。
     * @param[in] f 细层向量，仅检查元数据和地址。
     * @param[in] c 粗层向量，仅检查元数据和地址。
     * @throws std::invalid_argument 长度或设备不匹配、使用非全局存储或两个向量起始地址相同。
     */
    template <linalg::Scalar T>
    void validateTransfer(const AggregateTransfer& t, const Vector<T>& f, const Vector<T>& c) {
        if (f.size() != size_t(t.fineRows_) || c.size() != size_t(t.coarseRows_) ||
            f.deviceId() != t.aggregate_.deviceId() || c.deviceId() != t.aggregate_.deviceId() ||
            f.memoryType() != MemoryType::Global || c.memoryType() != MemoryType::Global || f.data() == c.data()) {
            throw std::invalid_argument("Invalid aggregate transfer vectors");
        }
    }

    /*!
     * @brief 按聚合对细层向量求和，覆盖粗层向量。
     *
     * @details 对每个粗点，按 offsets_ 指定的范围读取 members_，以固定成员顺序累加对应的
     * 细层值。该操作实现 Pᵀ fine，可用于限制原右端或残差。设 n 为细层行数、g 为粗层行数，
     * 遍历 n 个成员并写出 g 个值。输出旧值不参与求和。
     *
     * @tparam T 细粗向量共同使用的实数类型。
     * @param[in] t 与这两个向量同设备的有效聚合传输表。
     * @param[in] fine 长度为 fineRows_ 的细层输入。
     * @param[out] coarse 长度为 coarseRows_ 的粗层输出。
     * @pre 两个向量使用独立的设备全局存储，调用者已同步外部访问。
     * @throws std::invalid_argument 长度、设备、存储策略或地址检查失败。
     * @throws CudaError 设备执行或同步失败，粗层输出可能已部分更新。
     * @note 函数等待设备操作完成后返回，并恢复调用前的当前设备。
     *
     * @code{.cpp}
     * restrictAggregates(transfer, residual, coarseRhs);
     * @endcode
     */
    template <linalg::Scalar T>
    void restrictAggregates(const AggregateTransfer& t, const Vector<T>& fine, Vector<T>& coarse) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::restrictAggregates", emberfield::NvtxColor::Magenta);
        validateTransfer(t, fine, coarse);
        linalg::detail::OperationScope scope(t.aggregate_.deviceId());
        operators::aggregation::restrictKernel(t.coarseRows_, t.offsets_.data(), t.members_.data(), fine.deviceData(),
                                               coarse.deviceData());
        hierarchy_detail::checkCuda(cudaGetLastError(), "AMG restriction");
        hierarchy_detail::checkCuda(cudaDeviceSynchronize(), "AMG restriction completion");
    }

    /*!
     * @brief 将粗层校正延拓并累加到现有细层近似解。
     *
     * @details 对每个细点 i，读取唯一聚合 m(i) 的粗值并加到 fine[i]。
     * 设 n 为细层阶数，执行 n 次读映射及加法。前平滑后的细层解因而可直接用于误差校正。
     * 需要用延拓值覆盖细层初值时，调用者先清零细层向量。
     *
     * @tparam T 细粗向量共同使用的实数类型。
     * @param[in] t 与这两个向量同设备的有效聚合传输表。
     * @param[in] coarse 长度为 coarseRows_ 的只读粗层校正。
     * @param[in,out] fine 长度为 fineRows_ 的细层近似解，进入时已初始化。
     * @pre 两个向量使用独立的设备全局存储，调用者已同步外部访问。
     * @throws std::invalid_argument 长度、设备、存储策略或地址检查失败。
     * @throws CudaError 设备执行或同步失败，细层解可能已部分更新。
     * @note 函数等待设备操作完成后返回，并恢复调用前的当前设备。
     *
     * @code{.cpp}
     * prolongAggregates(transfer, coarseCorrection, fineSolution);
     * @endcode
     */
    template <linalg::Scalar T>
    void prolongAggregates(const AggregateTransfer& t, const Vector<T>& coarse, Vector<T>& fine) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::prolongAggregates", emberfield::NvtxColor::Magenta);
        validateTransfer(t, fine, coarse);
        linalg::detail::OperationScope scope(t.aggregate_.deviceId());
        operators::aggregation::prolongKernel(t.fineRows_, t.aggregate_.data(), coarse.deviceData(), fine.deviceData());
        hierarchy_detail::checkCuda(cudaGetLastError(), "AMG prolongation");
        hierarchy_detail::checkCuda(cudaDeviceSynchronize(), "AMG prolongation completion");
    }

    /*!
     * @brief 借用可用的 GPU 粗层 LU 因子求解一个右端。
     *
     * @details 检查分解状态、阶数、设备和存储策略。在因子所属设备将右端载入临时向量，
     * 按主元表施加行交换，再依次解单位下三角和上三角系统，最后把结果转换到输出精度。
     * 右端先被完整读入，因此允许 rhs 和 x 使用同一向量。计算在设备上用 double 累积。
     *
     * @par 同步与复用
     * 调用检查启动状态并等待设备完成，随后恢复原 CUDA 设备。对 n 阶因子，每个右端的
     * 三角求解计算量为 O(n²)。因子和主元表保持只读，可用于下一次粗层访问。
     * 若设备执行失败，调用方应丢弃本次输出，x 可能已经被写入。
     *
     * @tparam T 输入输出向量的实数精度，支持 float 和 double。
     * @param[in] factor 已成功分解且保持有效的因子及主元表。
     * @param[in] rhs 粗层右端，使用全局存储，长度等于因子阶数。
     * @param[out] x 使用全局存储的解，长度和设备与 rhs 匹配。
     * @pre 因子及向量与设备计算之间的外部访问已经同步。
     * @throws std::invalid_argument 分解未成功，或向量的形状、设备、存储策略不符。
     * @throws CudaError 设备操作或同步失败。
     * @see emberfield::algorithms::multigrid::factorCoarse
     */
    template <linalg::Scalar T>
    void solveCoarse(const CoarseFactor& factor, const Vector<T>& rhs, Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::solveCoarse", emberfield::NvtxColor::Magenta);
        if (!factor.factored_ || rhs.size() != size_t(factor.rows_) || x.size() != rhs.size() ||
            rhs.deviceId() != factor.lu_.deviceId() || x.deviceId() != factor.lu_.deviceId() ||
            rhs.memoryType() != MemoryType::Global || x.memoryType() != MemoryType::Global) {
            throw std::invalid_argument("Invalid GPU coarse solve");
        }
        linalg::detail::OperationScope scope(factor.lu_.deviceId());
        operators::aggregation::triangular(factor.rows_, factor.lu_.data(), factor.pivots_.data(), rhs.deviceData(),
                                           x.deviceData());
        hierarchy_detail::checkCuda(cudaGetLastError(), "AMG coarse solve");
        hierarchy_detail::checkCuda(cudaDeviceSynchronize(), "AMG coarse completion");
    }

    /*!
     * @brief 将 CSR 的行偏移、列编号及系数转换为目标类型。
     *
     * @details 依输入长度创建三个目标缓冲区，分别转换各数组。空条目矩阵只转换行偏移。
     * 随后把新缓冲区交给设备 CSR 工厂。三类数组按原顺序逐项转换，保留同一位置结构，
     * 规范化、重复项合并和数值校验由后续调用完成。若 n 为输入行数、m 为存储条目数，
     * 转换读写量为 O(n+m)，返回矩阵独占新缓冲区。
     *
     * @tparam T 目标实数类型。
     * @tparam I 目标 CSR 索引类型。
     * @tparam U 源实数类型。
     * @tparam J 源 CSR 索引类型。
     * @param[in] a 借用的源矩阵。
     * @pre 当前 CUDA 设备与输入数组所属设备一致，数组可读取，且索引可由 I 表示。
     * @return 与输入尺寸相同、拥有独立设备数组的 CSR 矩阵。
     * @throws std::length_error 行数达到 INT_MAX 或存储条目数超过 INT_MAX / 2。
     * @throws CudaError CUDA 分配或转换失败。
     * @note 缩窄数值精度可能改变系数的有限性或对角有效性。
     */
    template <linalg::Scalar T, CsrIndex I, linalg::Scalar U, CsrIndex J>
    CsrMatrix<T, I> convertMatrix(const CsrMatrix<U, J>& a) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::convertMatrix", emberfield::NvtxColor::Magenta);
        if (a.rowCount() >= size_t(INT_MAX) || a.nonZeroCount() > size_t(INT_MAX / 2)) {
            throw std::length_error("AMG native index capacity exceeded");
        }
        CudaBuffer<I> rowOffsets(a.rowCount() + 1), columnIndices(a.nonZeroCount());
        CudaBuffer<T> entries(a.nonZeroCount());
        operators::aggregation::convert(rowOffsets.size(), a.rowOffsets().deviceData(), rowOffsets.data());
        if (!columnIndices.empty()) {
            operators::aggregation::convert(columnIndices.size(), a.columnIndices().deviceData(), columnIndices.data());
            operators::aggregation::convert(entries.size(), a.values().deviceData(), entries.data());
        }
        hierarchy_detail::checkCuda(cudaGetLastError(), "AMG matrix conversion");
        return emberfield::makeDeviceCsr(a.rowCount(), a.columnCount(), std::move(rowOffsets), std::move(columnIndices),
                                         std::move(entries));
    }

    /*!
     * @brief 将输入转换为 AMG 粗化使用的 double 系数和 int 索引。
     * @tparam T 源系数精度。
     * @tparam I 源 CSR 索引类型。
     * @param[in] a 当前 CUDA 设备上的可读 CSR。
     * @return 独立拥有数组的原生格式矩阵。
     * @see emberfield::algorithms::multigrid::convertMatrix
     */
    template <linalg::Scalar T, CsrIndex I>
    CsrMatrix<double> toNativeMatrix(const CsrMatrix<T, I>& a) {
        return convertMatrix<double, int>(a);
    }

    /*!
     * @brief 将原生粗化矩阵转换为调用方应用层的精度和索引类型。
     * @tparam T 目标系数精度。
     * @tparam I 目标 CSR 索引类型。
     * @param[in] a 当前 CUDA 设备上的原生格式矩阵。
     * @return 独立拥有数组的目标类型矩阵。
     * @see emberfield::algorithms::multigrid::convertMatrix
     */
    template <linalg::Scalar T, CsrIndex I>
    CsrMatrix<T, I> fromNativeMatrix(const CsrMatrix<double>& a) {
        return convertMatrix<T, I>(a);
    }
} // namespace emberfield::algorithms::multigrid
