#include <Core/Algorithms/Solver/AmgHierarchy.cuh>
#include <Core/Operators/Reduction/Primitives.cuh>
#include <cmath>
#include <cstddef>
#include "AmgWorkspaceBuffer.cuh"

namespace emberfield::algorithms::multigrid {
    using hierarchy_detail::checkCuda;

    namespace {
        using Key = unsigned long long;
        using Matrix = CsrMatrix<double>;

        /*!
         * @brief 计算列号所需位数。

         * @param[in] rows 维度。

         * @pre 正维度。

         * @return 位数。

         * @code
         * columnBits(64);
         * @endcode
         */
        int columnBits(int rows) {
            int bits = 1;
            for (unsigned r = unsigned(rows - 1); r >>= 1;) {
                ++bits;
            }
            return bits;
        }

        /**
         * @brief 组合排序、归并、匹配、成员表及扫描缓存，跨层复用最大容量。
         * @details 仅成员临时快照在吸收时与最终映射交换所有权；不持有矩阵或层次。
         * @code
         * Workspace workspace(false);
         * @endcode
         */
        struct Workspace {
            hierarchy_detail::WorkspaceBuffer<Key> inputKeys_, //!< 输入粗层坐标键。
                sortedKeys_, //!< 按键排序后的坐标。
                uniqueKeys_; //!< 压缩重复项后的坐标。
            hierarchy_detail::WorkspaceBuffer<double> inputValues_, //!< 待排序的坐标数值。
                sortedValues_, //!< 按坐标重排的数值。
                uniqueValues_, //!< 按唯一坐标归并后的数值。
                maximum_; //!< 各行最大非对角连接强度。
            hierarchy_detail::WorkspaceBuffer<int> count_, //!< 设备侧计数工作区。
                mate_, //!< 各节点的匹配伙伴。
                proposal_, //!< 各节点本轮提议的目标。
                flags_, //!< 用于前缀扫描的标志。
                prefix_; //!< 标志的前缀计数。
            hierarchy_detail::WorkspaceBuffer<int> sizes_, //!< 各聚集体的成员数。
                memberSlots_, //!< 每个聚集体的固定成员槽。
                nextMap_; //!< 一次吸收后所用的映射快照。
            hierarchy_detail::WorkspaceBuffer<double> proposalWeight_; //!< 单点提议强度。
            hierarchy_detail::WorkspaceBuffer<unsigned char> scratch_; //!< CUB 临时存储。
            bool compact_; //!< 是否使用紧凑排序键。

            /*!
             * @brief 创建复用缓存。
             * @param[in] compactKeys 紧凑键开关。
             * @pre 当前设备有效。
             * @note 无返回值。
             * @code
             * Workspace workspace(true);
             * @endcode
             */
            explicit Workspace(bool compactKeys = false) : count_(1), compact_(compactKeys) {}

            /*!
             * @brief 查询键的列位宽。
             * @param[in] rows 阶数。
             * @pre 正数。
             * @return 位宽。
             * @code
             * workspace.bits(64);
             * @endcode
             */
            int bits(int rows) const { return compact_ ? columnBits(rows) : 32; }

            /*!
             * @brief 增长坐标缓冲区。
             * @param[in] n 条目数。
             * @pre 非负。
             * @note 无返回值。
             * @code
             * workspace.entries(10);
             * @endcode
             */
            void entries(int n) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::Workspace::entries",
                                            emberfield::NvtxColor::Magenta);
                inputKeys_.reserve(n);
                sortedKeys_.reserve(n);
                inputValues_.reserve(n);
                sortedValues_.reserve(n);
                if (!compact_) {
                    uniqueKeys_.reserve(n);
                    uniqueValues_.reserve(n);
                }
            }

            /**
             * @brief 回传设备标量，无参数。
             * @pre count 已写入。
             * @return 标量。
             * @code
             * workspace.scalar();
             * @endcode
             */
            int scalar() {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::Workspace::scalar", emberfield::NvtxColor::Magenta);
                int result;
                checkCuda(cudaMemcpy(&result, count_.data(), sizeof(int), cudaMemcpyDeviceToHost),
                          "AMG scalar download");
                return result;
            }

            /*!
             * @brief 复用临时容量执行 GPU 排他前缀和。
             * @param[in] in 输入。
             * @param[out] out 输出。
             * @param[in] n 长度。
             * @pre 数组有效且不别名。
             * @note 无返回值。
             * @code
             * workspace.scan(flags,prefix,n);
             * @endcode
             */
            void scan(int* in, int* out, int n) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::Workspace::scan", emberfield::NvtxColor::Magenta);
                size_t bytes = 0;
                checkCuda(operators::reduction::exclusiveSum(nullptr, bytes, in, out, n), "AMG scan size");
                scratch_.reserve(bytes);
                checkCuda(operators::reduction::exclusiveSum(scratch_.data(), bytes, in, out, n), "AMG scan");
            }
        };

        /*!
         * @brief CUB 坐标排序与重复键归并，供规范化、强图和 Galerkin 复用。
         * @param[in] workspace 复用存储，输入位于 inputKeys_/inputValues_。
         * @param[out] rows 输出阶数。


         * @param[in] nnz 输入条目数。


         * @param[in] reduce 求和或最大权归并。
         * @pre 坐标非负且小于 rows，nnz 可由 int 表示，当前设备正确。
         * @return 行列有序、无重复坐标的 CSR，保留归并得到的显式零。
         * @details 排序和归并使用互不重叠的输入输出。紧凑键可复用排序前的输入存储。
         * 唯一项计数回传后分配准确大小的矩阵，再统计行数、前缀扫描生成行偏移。
         * @code
         * auto coarse=compress(workspace,rows,nnz,Sum{});
         * @endcode
         */
        Matrix compress(Workspace& workspace, int rows, int nnz, bool maximum) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::compress", emberfield::NvtxColor::Magenta);
            if (nnz == 0) {
                CudaBuffer<int> rowOffsets(size_t(rows) + 1), columnIndices;
                CudaBuffer<double> entries;
                checkCuda(cudaMemset(rowOffsets.data(), 0, (size_t(rows) + 1) * sizeof(int)), "AMG empty graph");
                return emberfield::makeDeviceCsr(rows, rows, std::move(rowOffsets), std::move(columnIndices),
                                                 std::move(entries));
            }
            const int bits = workspace.bits(rows), endBit = bits + columnBits(rows);
            size_t bytes = 0;
            {
                EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::compress/sort");
                checkCuda(operators::reduction::sortPairs(nullptr, bytes, workspace.inputKeys_.data(),
                                                          workspace.sortedKeys_.data(), workspace.inputValues_.data(),
                                                          workspace.sortedValues_.data(), nnz, 0, endBit),
                          "AMG sort size");
                workspace.scratch_.reserve(bytes);
                checkCuda(operators::reduction::sortPairs(workspace.scratch_.data(), bytes, workspace.inputKeys_.data(),
                                                          workspace.sortedKeys_.data(), workspace.inputValues_.data(),
                                                          workspace.sortedValues_.data(), nnz, 0, endBit),
                          "AMG sort");
            }
            bytes = 0;

            Key* uniqueKeys = workspace.compact_ ? workspace.inputKeys_.data() : workspace.uniqueKeys_.data();
            double* uniqueValues = workspace.compact_ ? workspace.inputValues_.data() : workspace.uniqueValues_.data();
            {
                EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::compress/reduceByKey");
                checkCuda(operators::reduction::reduceByKey(nullptr, bytes, workspace.sortedKeys_.data(), uniqueKeys,
                                                            workspace.sortedValues_.data(), uniqueValues,
                                                            workspace.count_.data(), maximum, nnz),
                          "AMG reduce size");
                workspace.scratch_.reserve(bytes);
                checkCuda(operators::reduction::reduceByKey(
                              workspace.scratch_.data(), bytes, workspace.sortedKeys_.data(), uniqueKeys,
                              workspace.sortedValues_.data(), uniqueValues, workspace.count_.data(), maximum, nnz),
                          "AMG reduce");
            }
            int unique = workspace.scalar();
            CudaBuffer<int> rowOffsets(size_t(rows) + 1), columnIndices(unique);
            CudaBuffer<double> entries(unique);
            workspace.flags_.reserve(size_t(rows) + 1);
            checkCuda(cudaMemset(workspace.flags_.data(), 0, (size_t(rows) + 1) * sizeof(int)), "AMG row counts");
            operators::aggregation::unpack(unique, uniqueKeys, uniqueValues, workspace.flags_.data(),
                                           columnIndices.data(), entries.data(), bits);
            workspace.scan(workspace.flags_.data(), rowOffsets.data(), rows + 1);
            return emberfield::makeDeviceCsr(rows, rows, std::move(rowOffsets), std::move(columnIndices),
                                             std::move(entries));
        }

        /*!
         * @brief 将细条目映射到粗坐标后归并，不产生稀疏乘法中间结果。
         * @param[in] a 细矩阵。

         * @param[in] map 细到粗映射，空表示规范化原坐标。
         * @param[out] rows 输出阶数。

         * @param[in,out] workspace 工作区。

         * @pre 有效映射、当前设备正确。
         * @return 粗矩阵，条目数不超过输入。

         * @code
         * auto ac=galerkin(a,map,rows,workspace);
         * @endcode
         */
        Matrix assembleGalerkin(const Matrix& a, const int* map, int rows, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::galerkin", emberfield::NvtxColor::Magenta);
            int nnz = int(a.nonZeroCount());
            workspace.entries(nnz);
            operators::aggregation::mapEntries(
                int(a.rowCount()), a.rowOffsets().deviceData(), a.columnIndices().deviceData(), a.values().deviceData(),
                map, workspace.inputKeys_.data(), workspace.inputValues_.data(), workspace.bits(rows));
            return compress(workspace, rows, nnz, false);
        }

        /*!
         * @brief 校验层矩阵并保存行最大非对角强度。
         * @param[in] a 输入矩阵或系数。
         * @param[in,out] workspace 复用 GPU 工作区。
         * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
         * @note 无返回值。
         * @details 仅读回标量错误标志；对角缺失、零或倒数非有限均拒绝。
         * @code
         * validateMatrix(a,workspace);
         * @endcode
         */
        void validateMatrix(const Matrix& a, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::validateMatrix", emberfield::NvtxColor::Magenta);
            checkCuda(cudaMemset(workspace.count_.data(), 0, sizeof(int)), "AMG validation flag");
            workspace.maximum_.reserve(a.rowCount());
            operators::aggregation::validate(int(a.rowCount()), a.rowOffsets().deviceData(),
                                             a.columnIndices().deviceData(), a.values().deviceData(),
                                             workspace.count_.data(), workspace.maximum_.data());
            if (workspace.scalar()) {
                throw std::invalid_argument(
                    "Native AMG: missing/zero diagonal, non-finite value or reciprocal in hierarchy");
            }
        }

        /*!
         * @brief 构造对称强图，先计数扫描，再填充双向边，最后最大权归并。
         * @param[in] a 规范矩阵。

         * @param[in] threshold 强度阈值。

         * @param[in,out] workspace 已缓存行最大强度的工作区。
         * @pre 已对同一矩阵调用 validateMatrix。

         * @return 无自环的对称正权图。
         * @code
         * auto graph=strengthGraph(a,.25,workspace);
         * @endcode
         */
        Matrix strengthGraph(const Matrix& a, double threshold, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::strengthGraph", emberfield::NvtxColor::Magenta);
            if (a.nonZeroCount() > size_t(INT_MAX / 2)) {
                throw std::overflow_error("Native AMG: strength graph exceeds 32-bit capacity");
            }
            int n = int(a.rowCount());
            workspace.flags_.reserve(size_t(n) + 1);
            workspace.prefix_.reserve(size_t(n) + 1);
            checkCuda(cudaMemset(workspace.flags_.data() + n, 0, sizeof(int)), "AMG strength counter");
            operators::aggregation::strength(n, a.rowOffsets().deviceData(), a.columnIndices().deviceData(),
                                             a.values().deviceData(), workspace.maximum_.data(), threshold, nullptr,
                                             nullptr, workspace.flags_.data(), workspace.bits(n));
            workspace.scan(workspace.flags_.data(), workspace.prefix_.data(), n + 1);
            int nnz = 0;
            checkCuda(cudaMemcpy(&nnz, workspace.prefix_.data() + n, sizeof(int), cudaMemcpyDeviceToHost),
                      "AMG strong edge count");
            workspace.entries(nnz);
            operators::aggregation::strength(n, a.rowOffsets().deviceData(), a.columnIndices().deviceData(),
                                             a.values().deviceData(), workspace.maximum_.data(), threshold,
                                             workspace.inputKeys_.data(), workspace.inputValues_.data(),
                                             workspace.prefix_.data(), workspace.bits(n));
            return compress(workspace, n, nnz, true);
        }

        /*!
         * @brief 同步互选匹配，每轮先完成全部提议，再接受相互提议的边。
         * @param[in] graph 对称正权图。


         * @param[in] rounds 固定轮数。


         * @param[out] map 输出连续聚合编号。
         * @param[in,out] workspace 工作区。


         * @pre map 容量等于图阶数，当前设备正确。
         * @return 聚合数量。


         * @details 未匹配点独立成组；根为较小端点，排他前缀和压缩编号。
         * 两个独立内核保证提议读取一致快照，不能将读写合并为顺序贪心。
         * @code
         * auto count=pair(graph,8,map,workspace);
         * @endcode
         */
        int pair(const Matrix& graph, int rounds, int* map, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::pair", emberfield::NvtxColor::Magenta);
            int n = int(graph.rowCount());
            workspace.mate_.reserve(n);
            workspace.proposal_.reserve(n);
            workspace.flags_.reserve(size_t(n) + 1);
            workspace.prefix_.reserve(size_t(n) + 1);
            checkCuda(cudaMemset(workspace.mate_.data(), 0xff, size_t(n) * sizeof(int)), "AMG unmatched flags");
            algorithms::solver::matching(n, graph.rowOffsets().deviceData(), graph.columnIndices().deviceData(),
                                         graph.values().deviceData(), rounds, workspace.mate_.data(),
                                         workspace.proposal_.data());
            operators::aggregation::roots(n, workspace.mate_.data(), workspace.flags_.data());
            workspace.scan(workspace.flags_.data(), workspace.prefix_.data(), n + 1);
            operators::aggregation::assign(n, workspace.mate_.data(), workspace.prefix_.data(), map);
            int count;
            checkCuda(cudaMemcpy(&count, workspace.prefix_.data() + n, sizeof(int), cudaMemcpyDeviceToHost),
                      "AMG aggregate count");
            return count;
        }

        /*!
         * @brief 按第一阶段聚合收缩强图，聚合内边删除，平行边取最大权。
         * @param[in] g 强图。


         * @param[in] map 连续聚合编号。


         * @param[in] rows 粗阶数。


         * @param[in,out] workspace 工作区。
         * @pre 映射合法、当前设备正确。


         * @return 第二阶段匹配的强图。
         * @code
         * auto contracted=contractGraph(graph,map,rows,workspace);
         * @endcode
         */
        Matrix contractGraph(const Matrix& g, const int* map, int rows, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::contractGraph", emberfield::NvtxColor::Magenta);
            int n = int(g.rowCount());
            workspace.flags_.reserve(size_t(n) + 1);
            workspace.prefix_.reserve(size_t(n) + 1);
            checkCuda(cudaMemset(workspace.flags_.data() + n, 0, sizeof(int)), "AMG graph count");
            operators::aggregation::mapGraph(n, g.rowOffsets().deviceData(), g.columnIndices().deviceData(),
                                             g.values().deviceData(), map, workspace.flags_.data(), nullptr, nullptr,
                                             workspace.bits(rows));
            workspace.scan(workspace.flags_.data(), workspace.prefix_.data(), n + 1);
            int nnz = 0;
            checkCuda(cudaMemcpy(&nnz, workspace.prefix_.data() + n, sizeof(int), cudaMemcpyDeviceToHost),
                      "AMG contracted edge count");
            workspace.entries(nnz);
            operators::aggregation::mapGraph(n, g.rowOffsets().deviceData(), g.columnIndices().deviceData(),
                                             g.values().deviceData(), map, workspace.prefix_.data(),
                                             workspace.inputKeys_.data(), workspace.inputValues_.data(),
                                             workspace.bits(rows));
            return compress(workspace, rows, nnz, true);
        }

        /*!
         * @brief 重建聚合大小及排序成员槽。
         * @param[in] n 本阶段工作维度。
         * @param[in] coarse 粗层维度或粗向量。
         * @param[in] map 细到粗聚合映射，规范化时允许为空。
         * @param[in,out] workspace 复用 GPU 工作区。
         * @pre 当前设备正确，数组有效，维度与本阶段匹配，结构由上一阶段验证。
         * @note 无返回值。
         * @details 每轮吸收后重建，使下一轮始终读取完整的新快照。
         * @code
         * members(n,coarse,map,workspace);
         * @endcode
         */
        void members(int n, int coarse, const int* map, Workspace& workspace) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::members", emberfield::NvtxColor::Magenta);
            workspace.sizes_.reserve(size_t(coarse) + 1);
            workspace.memberSlots_.reserve(size_t(coarse) * 4);
            checkCuda(cudaMemset(workspace.sizes_.data(), 0, (size_t(coarse) + 1) * sizeof(int)), "AMG member sizes");
            operators::aggregation::slotMembers(n, map, workspace.sizes_.data(), workspace.memberSlots_.data());
            operators::aggregation::sortMembers(coarse, workspace.sizes_.data(), workspace.memberSlots_.data());
        }

        /*!
         * @brief 两阶段匹配并组合映射，再按快照执行两轮受容量约束的单点吸收。
         * @param[in] graph 强图。


         * @param[in] matchingRounds 每阶段匹配次数。


         * @param[in] absorbSingletons 吸收开关。
         * @param[in,out] workspace 工作区。


         * @param[out] histogram 输出四种聚合规模的计数，调用方先清零。
         * @pre 对称正权无自环图，当前设备正确。


         * @return 完整 GPU 传输表。
         * @details 每轮吸收先按旧映射生成提议，目标在排序成员邻接中选择最多剩余容量个
         * 来源；接受写入 nextMap_，然后交换并重建成员表。没有轮内级联吸收。
         * 最后压缩空编号，生成成员 CSR，使限制按确定顺序求和且无需浮点原子加法。
         * @code
         * auto t=aggregateImpl(graph,8,true,workspace,histogram);
         * @endcode
         */
        AggregateTransfer aggregateImpl(const Matrix& graph, int matchingRounds, bool absorbSingletons,
                                        Workspace& workspace, int* histogram) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::aggregateImpl", emberfield::NvtxColor::Magenta);
            int n = int(graph.rowCount());
            AggregateTransfer t;
            t.fineRows_ = n;
            t.aggregate_ = CudaBuffer<int>(n);
            int first = pair(graph, matchingRounds, t.aggregate_.data(), workspace);

            auto contracted = contractGraph(graph, t.aggregate_.data(), first, workspace);
            hierarchy_detail::WorkspaceBuffer<int> second(first);
            t.coarseRows_ = pair(contracted, matchingRounds, second.data(), workspace);
            operators::aggregation::compose(n, t.aggregate_.data(), second.data());
            members(n, t.coarseRows_, t.aggregate_.data(), workspace);
            if (absorbSingletons) {
                workspace.proposal_.reserve(n);
                workspace.proposalWeight_.reserve(n);
                if (workspace.nextMap_.buffer_.size() != size_t(n)) {
                    workspace.nextMap_.buffer_ = CudaBuffer<int>(n);
                }
                algorithms::solver::absorbSingletons(n, t.coarseRows_, graph.rowOffsets().deviceData(),
                                                     graph.columnIndices().deviceData(), graph.values().deviceData(),
                                                     t.aggregate_.data(), workspace.nextMap_.data(),
                                                     workspace.sizes_.data(), workspace.memberSlots_.data(),
                                                     workspace.proposal_.data(), workspace.proposalWeight_.data());
                int coarse = t.coarseRows_;
                workspace.flags_.reserve(size_t(coarse) + 1);
                workspace.prefix_.reserve(size_t(coarse) + 1);
                operators::aggregation::occupied(coarse, workspace.sizes_.data(), workspace.flags_.data());
                workspace.scan(workspace.flags_.data(), workspace.prefix_.data(), coarse + 1);
                operators::aggregation::compose(n, t.aggregate_.data(), workspace.prefix_.data());
                checkCuda(
                    cudaMemcpy(&t.coarseRows_, workspace.prefix_.data() + coarse, sizeof(int), cudaMemcpyDeviceToHost),
                    "AMG absorbed count");
                members(n, t.coarseRows_, t.aggregate_.data(), workspace);
            }
            t.members_ = CudaBuffer<int>(n);
            t.offsets_ = CudaBuffer<int>(size_t(t.coarseRows_) + 1);
            workspace.scan(workspace.sizes_.data(), t.offsets_.data(), t.coarseRows_ + 1);
            operators::aggregation::packMembers(t.coarseRows_, workspace.sizes_.data(), workspace.memberSlots_.data(),
                                                t.offsets_.data(), t.members_.data(), histogram);
            return t;
        }


    } // namespace

    struct AggregationWorkspace::Impl {
        Workspace workspace_; //!< 可复用 CUB 及匹配缓冲区。
        int device_; //!< 创建时的设备。

        explicit Impl(bool compact) : workspace_(compact) {
            checkCuda(cudaGetDevice(&device_), "AMG workspace device");
        }
    };

    AggregationWorkspace::AggregationWorkspace(bool compactKeys) : impl_(std::make_unique<Impl>(compactKeys)) {}

    AggregationWorkspace::~AggregationWorkspace() = default;

    CsrMatrix<double> canonicalize(const CsrMatrix<double>& a, AggregationWorkspace& resources) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::AggregationWorkspace::canonical",
                                    emberfield::NvtxColor::Magenta);
        linalg::detail::OperationScope scope(resources.impl_->device_);
        if (!a.rowCount() || a.rowCount() >= size_t(INT_MAX) || a.rowCount() != a.columnCount() ||
            a.nonZeroCount() > size_t(INT_MAX / 2) || a.rowOffsets().deviceId() != resources.impl_->device_) {
            throw std::invalid_argument("AMG requires nonempty square int32-capacity CSR on workspace device");
        }
        auto& workspace = resources.impl_->workspace_;
        checkCuda(cudaMemset(workspace.count_.data(), 0, sizeof(int)), "CSR canonical flag");
        operators::aggregation::checkCanonical(int(a.rowCount()), int(a.nonZeroCount()), a.rowOffsets().deviceData(),
                                               a.columnIndices().deviceData(), a.values().deviceData(),
                                               workspace.count_.data());
        const int state = workspace.scalar();
        if (state & 2) {
            throw std::invalid_argument("AMG invalid CSR or nonfinite coefficient");
        }
        return state == 0 ? a : assembleGalerkin(a, nullptr, int(a.rowCount()), workspace);
    }

    void validateLevel(const CsrMatrix<double>& a, AggregationWorkspace& resources) {
        linalg::detail::OperationScope scope(resources.impl_->device_);
        validateMatrix(a, resources.impl_->workspace_);
    }

    CsrMatrix<double> buildStrengthGraph(const CsrMatrix<double>& a, double threshold,
                                         AggregationWorkspace& resources) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::AggregationWorkspace::strength",
                                    emberfield::NvtxColor::Magenta);
        if (!std::isfinite(threshold) || threshold < 0 || threshold > 1) {
            throw std::invalid_argument("Invalid strength threshold");
        }
        linalg::detail::OperationScope scope(resources.impl_->device_);
        validateMatrix(a, resources.impl_->workspace_);
        return strengthGraph(a, threshold, resources.impl_->workspace_);
    }

    AggregateTransfer buildAggregates(const CsrMatrix<double>& graph, int rounds, bool absorbSingletons,
                                      AggregationWorkspace& resources) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::AggregationWorkspace::aggregate",
                                    emberfield::NvtxColor::Magenta);
        if (rounds < 1 || rounds > 8 || !graph.rowCount()) {
            throw std::invalid_argument("Invalid matching configuration");
        }
        linalg::detail::OperationScope scope(resources.impl_->device_);
        CudaBuffer<int> histogram(4);
        checkCuda(cudaMemset(histogram.data(), 0, 4 * sizeof(int)), "AMG histogram");
        auto transfer = aggregateImpl(graph, rounds, absorbSingletons, resources.impl_->workspace_, histogram.data());
        histogram.copyToHost(transfer.histogram_);
        checkCuda(cudaGetLastError(), "AMG aggregation");
        return transfer;
    }

    CsrMatrix<double> galerkin(const CsrMatrix<double>& a, const AggregateTransfer& t,
                               AggregationWorkspace& resources) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::AggregationWorkspace::galerkin",
                                    emberfield::NvtxColor::Magenta);
        if (a.rowCount() != size_t(t.fineRows_) || t.coarseRows_ < 1) {
            throw std::invalid_argument("AMG transfer dimension mismatch");
        }
        linalg::detail::OperationScope scope(resources.impl_->device_);
        return assembleGalerkin(a, t.aggregate_.data(), t.coarseRows_, resources.impl_->workspace_);
    }

    CoarseFactor factorCoarse(const CsrMatrix<double>& a) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::factorCoarse", emberfield::NvtxColor::Magenta);
        if (!a.rowCount() || a.rowCount() > 64 || a.rowCount() != a.columnCount()) {
            throw std::invalid_argument("GPU LU requires order 1..64");
        }
        linalg::detail::OperationScope scope(a.rowOffsets().deviceId());
        CoarseFactor result;
        result.rows_ = int(a.rowCount());
        result.lu_ = CudaBuffer<double>(a.rowCount() * a.rowCount());
        result.pivots_ = CudaBuffer<int>(a.rowCount());
        CudaBuffer<int> bad(1);
        operators::aggregation::factor(result.rows_, a.rowOffsets().deviceData(), a.columnIndices().deviceData(),
                                       a.values().deviceData(), result.lu_.data(), result.pivots_.data(), bad.data());
        int flag{};
        bad.copyToHost(std::span<int>(&flag, 1));
        result.singular_ = flag != 0;
        result.factored_ = !result.singular_;
        checkCuda(cudaGetLastError(), "AMG coarse factor");
        return result;
    }

    CoarseningStep coarsenLevel(const CsrMatrix<double>& matrix, int depth, int maxLevels, int coarseRows,
                                double strengthThreshold, int matchingRounds, bool absorbSingletons,
                                AggregationWorkspace& resources) {
        CoarseningStep step;
        if (matrix.rowCount() <= static_cast<std::size_t>(coarseRows)) {
            step.stop_ = CoarseningStop::CoarseSize;
        }
        else if (depth + 1 == maxLevels) {
            step.stop_ = CoarseningStop::LevelLimit;
        }
        else {
            auto graph = buildStrengthGraph(matrix, strengthThreshold, resources);
            if (!graph.nonZeroCount()) {
                step.stop_ = CoarseningStop::EmptyGraph;
            }
            else {
                step.transfer_ = buildAggregates(graph, matchingRounds, absorbSingletons, resources);
                if (step.transfer_.coarseRows_ >= step.transfer_.fineRows_) {
                    step.stop_ = CoarseningStop::NoContraction;
                }
                else {
                    step.coarse_ = galerkin(matrix, step.transfer_, resources);
                }
            }
        }
        return step;
    }

    const char* stopReason(CoarseningStop stop) {
        switch (stop) {
        case CoarseningStop::CoarseSize:
            return "coarse size";
        case CoarseningStop::LevelLimit:
            return "level limit";
        case CoarseningStop::EmptyGraph:
            return "empty strength graph";
        case CoarseningStop::NoContraction:
            return "no contraction";
        case CoarseningStop::None:
            return "";
        }
        return "";
    }
} // namespace emberfield::algorithms::multigrid
