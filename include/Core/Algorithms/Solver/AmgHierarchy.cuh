/**
 * @file include/Core/Algorithms/Solver/AmgHierarchy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造 GPU 聚合多重网格的粗层与传输数据。
 *
 * @details 按规范化、强图、聚合和 Galerkin
 * 计算的顺序处理每层，并报告达到目标或无法继续收缩的原因。聚合工作区可跨层复用，
 * 转移表保留细粗编号及稳定成员列表；本文件还提供粗层 LU 与向量传输入口。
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
     * @brief 组合拥有分片常数延拓的映射与排序成员表。
     * @details 每个细点恰好属于一个聚合，每聚合最多四点。P[i,map[i]]=1，R=P^T。
     * offsets/members 按细点编号排序，限制逐聚合求和，不使用浮点原子操作。
     * @code
     * auto transfer = setup.aggregate(graph,8,true);
     * @endcode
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
     * @brief GPU 小规模部分主元 LU 的所有者，失败时保留状态供调用方选择 Jacobi。
     * @code
     * auto factor = factorCoarse(matrix);
     * @endcode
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
     * @brief 独占 AMG 层次构建中的 GPU 临时资源。
     *
     * @details
     * 构造时记录当前设备，与该设备上的排序、归约及匹配缓存保持一致。规范化、强图、聚合和 Galerkin
     * 可在相同实例上顺序工作， 让处理更小的后续层时使用先前分配的缓冲区。
     *
     * 模式选择影响坐标排序键的位数和临时空间需求。资源在析构时由缓冲区对象释放，矩阵及已返回的传输表由调用方独立持有。实例不可复制。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto resources = AggregationWorkspace{true};
     * auto canonical = canonicalize(matrix, resources);
     * auto graph = buildStrengthGraph(canonical, 0.25, resources);
     * @endcode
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
        ~AggregationWorkspace();
        AggregationWorkspace(const AggregationWorkspace&) = delete;
        AggregationWorkspace& operator=(const AggregationWorkspace&) = delete;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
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
     * @brief 在设备上生成 AMG 所用的规范 CSR 方阵。
     *
     * @details
     * 先检查非空方阵、索引容量和所属设备，并以设备扫描判断列是否严格有序及数值有效。若输入已规范，返回它的独立副本；
     * 可规范化的无序项或重复项经坐标排序及求和处理。
     *
     * 结果仍使用 device CSR；它可供 validateLevel、强图和 Galerkin 借用。当前绑定的 workspace
     * 可为之后的粗层继续重用。
     * @param[in] a 使用 double 数值和 32 位索引的输入矩阵。
     * @param[in,out] resources 矩阵所属设备上的聚合工作区。
     * @return 由调用方持有的规范矩阵。
     * @throws std::invalid_argument 形状、设备、结构或有限性不满足限制。
     *
     * @code{.cpp}
     * auto normalized = canonicalize(matrix, resources);
     * @endcode
     */
    CsrMatrix<double> canonicalize(const CsrMatrix<double>& a, AggregationWorkspace& resources);
    /*!
     * @brief 检查 AMG 层矩阵并建立行强度数据。
     *
     * @details
     * 借助设备检查验证有限数值、非零对角和有限倒数，并计算各行非对角绝对幅值上界。该阶段同时确认可安全使用后续的强图处理。
     *
     * 层数据由调用方持有，检查只写资源内的状态和工作数组。失败时调用方应重新构造候选或拒绝本层。
     * @param[in] a 当前层的规范非空方阵。
     * @param[in,out] resources 同设备聚合工作区。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 矩阵或对角检查失败。
     *
     * @code{.cpp}
     * validateLevel(matrix, resources);
     * @endcode
     */
    void validateLevel(const CsrMatrix<double>& a, AggregationWorkspace& resources);
    /*!
     * @brief 从 AMG 层矩阵生成双向对称强连接图。
     *
     * @details
     * 按每行非对角的最大绝对值归一化连接强度，并用阈值筛掉弱连接。候选按端点归并，同一双向边使用较大的强度；行内列次序归一且去掉自环。
     *
     * 返回图为独立的 device CSR，用于下一步匹配。没有有效连接时仍能返回对应阶数的空图，上层据此停止粗化。
     * @param[in] a 有限且已规范化的当前层方阵。
     * @param[in] threshold 相对行归一化门槛，属于闭区间 [0,1]。
     * @param[in,out] resources 复用排序和扫描数组。
     * @return 对称正权图的规范 CSR。
     * @throws std::invalid_argument 门槛无效或矩阵验证失败。
     *
     * @code{.cpp}
     * auto graph = buildStrengthGraph(a, 0.25, resources);
     * @endcode
     */
    CsrMatrix<double> buildStrengthGraph(const CsrMatrix<double>& a, double threshold, AggregationWorkspace& resources);
    /*!
     * @brief 通过两轮匹配和可选单点吸收建立聚合传输。
     *
     * @details
     * 先在原图做固定轮数的同步互选匹配，将首轮配对收缩成新图并再匹配。随后组合映射，按选项执行单点吸收，整理粗点到细点的有序成员列表及大小直方图。
     *
     * 每个细点只属于一个聚合，粗细映射供限制、延拓和 Galerkin 构造复用。结果由调用者拥有，临时数组继续留在工作区。
     * @param[in] graph 由 buildStrengthGraph 建立的非空图。
     * @param[in] rounds 每阶段匹配轮数，取 1 到 8。
     * @param[in] absorbSingletons 是否尝试吸收仍单独成组的点。
     * @param[in,out] resources 可写匹配和排序工作区。
     * @return 拥有细粗映射、成员表和大小统计的传输对象。
     * @throws std::invalid_argument 轮数不合法或图行数为零。
     *
     * @code{.cpp}
     * auto transfer = buildAggregates(graph, 8, true, resources);
     * @endcode
     */
    AggregateTransfer buildAggregates(const CsrMatrix<double>& graph, int rounds, bool absorbSingletons,
                                      AggregationWorkspace& resources);
    /*!
     * @brief 从细层矩阵与聚合映射构造 Galerkin 粗矩阵。
     *
     * @details
     * 对每个细层系数把行列下标替换为其粗聚合编号，再按新坐标排序并合并。映射所表达的延拓为分片常数，限制使用它的转置，所以粗项为
     * PᵀAP 中对应位置的和。
     *
     * 结果按粗行生成规范
     * CSR。原矩阵和传输表只读，排序及归并可复用工作区。粗矩阵的非零数不会超过本次映射前的输入条目数。
     * @param[in] a 与聚合的细层行数一致的矩阵。
     * @param[in] transfer 同源聚合传输表。
     * @param[in,out] resources 可写坐标、排序和归并工作区。
     * @return 由调用方持有的粗矩阵。
     * @throws std::invalid_argument 细层维度不匹配或粗层为空。
     *
     * @code{.cpp}
     * auto coarse = galerkin(a, transfer, resources);
     * @endcode
     */
    CsrMatrix<double> galerkin(const CsrMatrix<double>& a, const AggregateTransfer& transfer,
                               AggregationWorkspace& resources);

    enum class CoarseningStop { None, CoarseSize, LevelLimit, EmptyGraph, NoContraction };

    /**
     * @struct emberfield::algorithms::multigrid::CoarseningStep
     * @brief 携带一步 AMG 粗化的结果和停止原因。
     *
     * @details
     * stop_ 为 None 时下层矩阵可使用，转移表从当前层的细点映射至该粗层。非 None
     * 表示上层应结束构建并在本层选择粗求解器。
     *
     * 无有效收缩时可能已形成诊断用传输表，只有成功状态下的 coarse_ 和 transfer_ 才是可搭配使用的下层资源。
     */
    struct CoarseningStep {
        AggregateTransfer transfer_;
        CsrMatrix<double> coarse_;
        CoarseningStop stop_{CoarseningStop::None};
    };

    /*!
     * @brief 推进一层 AMG 粗化并报告终止原因。
     *
     * @details
     * 先检查是否达到粗层尺寸目标或允许层数上限。继续时生成强图并建立聚合；空强图或粗点数未减少时返回对应的终止原因。有严格收缩时才计算
     * Galerkin 粗矩阵。
     *
     * 返回对象同时保存转移表、粗矩阵及状态，由 Backend 决定如何接入下一层及分配求解器。排序与匹配资源供下一层顺序复用。
     * @param[in] matrix 已验证的当前层矩阵。
     * @param[in] depth 从 0 开始的当前层号。
     * @param[in] maxLevels 含当前层的层数上限。
     * @param[in] coarseRows 粗层尺寸目标。
     * @param[in] strengthThreshold 强连接相对门槛。
     * @param[in] matchingRounds 允许的同步匹配轮数。
     * @param[in] absorbSingletons 是否尝试吸收单点。
     * @param[in,out] resources 跨层复用的聚合工作区。
     * @return 表示继续粗化或停止原因的 CoarseningStep。
     *
     * @code{.cpp}
     * auto step = coarsenLevel(a, depth, maxLevels, target, 0.25, 8, true, resources);
     * @endcode
     */
    CoarseningStep coarsenLevel(const CsrMatrix<double>& matrix, int depth, int maxLevels, int coarseRows,
                                double strengthThreshold, int matchingRounds, bool absorbSingletons,
                                AggregationWorkspace& resources);
    /*!
     * @brief 把粗化停止状态映射到可记录的名称。
     *
     * @param[in] stop 粗化步骤报告的停止状态。
     * @return 可直接用于统计或日志的字符串，不转移存储所有权。
     *
     * @code{.cpp}
     * const auto* reason = stopReason(step.stop_);
     * @endcode
     */
    const char* stopReason(CoarseningStop stop);
    /*!
     * @brief 为小规模 GPU 粗层生成部分主元 LU。
     *
     * @details
     * 把规范 CSR 送入设备小矩阵分解，分配 double
     * 稠密因子和整型主元表，并读回状态确认分解是否有效。失败状态由结果表达，便于上层选择备用粗求解。
     *
     * 调用中选择矩阵所属设备，作用域结束后恢复线程原设备。可用因子在同一粗层的多个右端上顺序使用。
     * @param[in] a 阶数在 1 到 64 的规范非空方阵。
     * @return 拥有因子和主元的结果，并携带是否分解成功或奇异的状态。
     * @throws std::invalid_argument 矩阵阶数或形状非法。
     * @throws CudaError CUDA 操作失败。
     *
     * @code{.cpp}
     * const auto factor = factorCoarse(coarse);
     * @endcode
     */
    CoarseFactor factorCoarse(const CsrMatrix<double>& a);

    namespace hierarchy_detail {
        inline void checkCuda(cudaError_t status, const char* operation) {
            if (status != cudaSuccess) {
                throw CudaError(status, operation);
            }
        }
    } // namespace hierarchy_detail

    template <linalg::Scalar T>
    void validateTransfer(const AggregateTransfer& t, const Vector<T>& f, const Vector<T>& c) {
        if (f.size() != size_t(t.fineRows_) || c.size() != size_t(t.coarseRows_) ||
            f.deviceId() != t.aggregate_.deviceId() || c.deviceId() != t.aggregate_.deviceId() ||
            f.memoryType() != MemoryType::Global || c.memoryType() != MemoryType::Global || f.data() == c.data()) {
            throw std::invalid_argument("Invalid aggregate transfer vectors");
        }
    }
    /*!
     * @brief 将细层残差按聚合限制到粗层。
     *
     * @details
     * 以粗层成员偏移划分分组，依细点成员顺序对每组求和，生成 Pᵀ fine。粗层旧值不参与计算，细层向量保持只读。
     *
     * 向量必须匹配传输表且使用同设备全局存储；返回前同步。输入和输出各有自己的地址，同一缓冲不能同时解释成两层。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in] t 聚合成员表和细粗维度。
     * @param[in] fine 只读细层值。
     * @param[out] coarse 接收限制结果的粗层向量。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 形状、设备、存储策略或别名冲突。
     * @throws CudaError 设备执行失败。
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
     * @brief 把粗层校正延拓并累加到细层初值。
     *
     * @details
     * 每个细点通过映射找到唯一的粗聚合，把该粗值加到原细点值；这是分片常数延拓的累加形式。上层通常在粗求解完成以后使用，以保持前平滑近似解。
     *
     * 该操作同步返回，调度结束恢复进入调用前的设备。向量尺寸、全局存储及地址独立性应与传输表匹配。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in] t 细点到粗聚合的映射。
     * @param[in] coarse 只读粗层校正。
     * @param[in,out] fine 参与累加且接收延拓结果的细层向量。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 形状、设备、策略或别名错误。
     * @throws CudaError CUDA 操作失败。
     *
     * @code{.cpp}
     * prolongAggregates(transfer, coarseCorrection, x);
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
     * @brief 使用已准备的 GPU 粗层 LU 解线性系统。
     *
     * @details
     * 验证因子完成状态、向量长度、设备和全局存储；随后使用主元表和 LU
     * 完成设备三角求解。粗层因素保留，用于下一轮循环中的新右端。
     *
     * 输入输出可使用同一向量。函数完成同步并在退出时恢复线程设备；执行失败时输出可能被部分写入。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @param[in] factor 成功构造的小矩阵设备因子。
     * @param[in] rhs 对应粗层阶数的右端项。
     * @param[out] x 同维同设备的输出。
     * @note 本函数无返回值。
     * @throws std::invalid_argument 因子不可用或向量契约不符。
     * @throws CudaError 设备执行或同步失败。
     *
     * @code{.cpp}
     * solveCoarse(factor, coarseRhs, coarseX);
     * @endcode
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
     * @brief 转换全部 CSR 数组。
     * @param[in] a 输入。
     * @pre 维度可表示。
     * @return 目标矩阵。
     * @code
     * convertMatrix<float,int>(a);
     * @endcode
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
    template <linalg::Scalar T, CsrIndex I>
    CsrMatrix<double> toNativeMatrix(const CsrMatrix<T, I>& a) {
        return convertMatrix<double, int>(a);
    }
    template <linalg::Scalar T, CsrIndex I>
    CsrMatrix<T, I> fromNativeMatrix(const CsrMatrix<double>& a) {
        return convertMatrix<T, I>(a);
    }
} // namespace emberfield::algorithms::multigrid
