/**
 * @file src/Backend/Solver/Preconditioner/Amg.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 AMG 专属的聚合、传输、粗层 LU、循环与层次状态。
 * @details 算法参考非公开 YHAMG-GPU，内部运算以函数与组合解耦，仅供本模块使用。
 */
#include <Backend/Solver/LinearAlgebra/CsrFactory.cuh>
#include <Core/Algorithms/Solver/Aggregation.cuh>
/**
 * @namespace emberfield
 * @brief 提供 EmberField 的通用数据结构、算例计算和求解接口。
 */
/**
 * @namespace emberfield::multigrid
 * @brief 封装仅依赖 GPU 数组的 setup 与传输内核。
 */

#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/LinearAlgebra/Operations.cuh>
#include <Backend/Solver/Preconditioner/Amg.cuh>
#include <Backend/Solver/Smoother/Jacobi.cuh>
#include <Core/Algorithms/Solver/MultigridCycle.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Reduction/Primitives.cuh>
#include <Core/Operators/Sparse/Aggregation.cuh>
#include <array>
#include <climits>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
/**
 * @brief 提供 YHAMG-GPU 原生聚合算法的独立 GPU 运算及聚合传输接口。
 */

namespace emberfield {
    namespace {
        namespace multigrid {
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
             * @brief 复用 CUB 排序、归并、扫描工作区的独立聚合运算集。
             * @details 不持有层次或循环，不调用平滑器。强图、匹配、收缩、吸收和粗矩阵全部在 GPU 上执行。
             * 原生图索引为 int，权重与归并为 double，与参考实现一致。更宽索引或 float 的转换在组件边界进行。
             * 每次运算同步返回，调用方需先选择矩阵所属设备；实例不可并发调用。
             * @par 算法
             * 强图双向最大归并；固定轮数的同步互选匹配；收缩后再次匹配；可选两轮单点吸收；
             * 每聚合最多四点；Ac 直接映射细层坐标并求和，非零数不增加。不平滑或截断延拓。
             * @code
             * GpuAggregation setup; auto a=setup.canonical(matrix); auto g=setup.strength(a,.25);
             * @endcode
             */
            class GpuAggregation {
            public:
                /*!
                 * @brief 分配复用工作区。
                 * @param[in] compactKeys 使用最少位数的坐标键。
                 * @pre 当前设备有效。
                 * @note 无返回值。
                 * @code
                 * GpuAggregation setup(true);
                 * @endcode
                 */
                explicit GpuAggregation(bool compactKeys = false);
                /**
                 * @brief 释放工作区，无参数。
                 * @pre 无并发访问。
                 * @note 无返回值。
                 * @code
                 * { GpuAggregation setup; }
                 * @endcode
                 */
                ~GpuAggregation();
                GpuAggregation(const GpuAggregation&) = delete; //!< 工作区不可复制。
                GpuAggregation& operator=(const GpuAggregation&) = delete; //!< 工作区不可复制。
                /*!
                 * @brief GPU 排序并求和重复条目；已规范时仅复制。
                 * @param[in] a 输入方阵。
                 * @pre 非空、有限、合法，rows<INT_MAX，nnz<=INT_MAX/2。
                 * @return 规范矩阵。
                 * @code
                 * auto canonicalA=setup.canonical(a);
                 * @endcode
                 */
                CsrMatrix<double> canonical(const CsrMatrix<double>& a);
                /*!
                 * @brief 校验有限值、非零对角及有限倒数，并缓存行最大非对角强度。
                 * @param[in] a 规范方阵。
                 * @pre 当前设备正确。
                 * @note 无返回值；不合法抛异常。
                 * @code
                 * setup.validate(a);
                 * @endcode
                 */
                void validate(const CsrMatrix<double>& a);
                /*!
                 * @brief 生成对称强图，各方向的归一化强度取最大值。
                 * @param[in] a 规范方阵。
                 * @param[in] threshold 相对行最大非对角阈值。
                 * @pre threshold 在 [0,1]。
                 * @return 有序无自环强图。
                 * @code
                 * auto g=setup.strength(a,.25);
                 * @endcode
                 */
                CsrMatrix<double> strength(const CsrMatrix<double>& a, double threshold);
                /*!
                 * @brief 原图匹配、收缩匹配、组合映射和两轮单点吸收。
                 * @param[in] graph 对称正权无自环强图。
                 * @param[in] rounds 匹配轮数 1..8。
                 * @param[in] absorbSingletons 是否执行单点吸收。
                 * @pre 图由 strength 生成。
                 * @return GPU 传输表和聚合统计。
                 * @code
                 * auto t=setup.aggregate(g,8,true);
                 * @endcode
                 */
                AggregateTransfer aggregate(const CsrMatrix<double>& graph, int rounds, bool absorbSingletons);
                /*!
                 * @brief 映射细矩阵行列后排序求和，计算 Ac=P^T*A*P。
                 * @param[in] a 细层方阵。
                 * @param[in] t 传输映射。
                 * @pre 维度设备匹配。
                 * @return 有序粗矩阵，nnz<=a.nnz。
                 * @code
                 * auto ac=setup.galerkin(a,t);
                 * @endcode
                 */
                CsrMatrix<double> galerkin(const CsrMatrix<double>& a, const AggregateTransfer& t);

            private:
                struct Impl; //!< CUB 工作区实现。
                std::unique_ptr<Impl> impl_; //!< 独占工作区。
            };
            /*!
             * @brief GPU 聚合限制 coarse=P^T*fine。
             * @param[in] t 映射。
             * @param[in] fine 细层输入。
             * @param[in] coarse 粗层输出。
             * @pre 同设备 global 向量，维度匹配且不别名。
             * @note 无返回值。
             * @code
             * restrictAggregates(t,r,bc);
             * @endcode
             */
            template <linalg::Scalar T>
            void restrictAggregates(const AggregateTransfer& t, const Vector<T>& fine, Vector<T>& coarse);
            /*!
             * @brief GPU 延拓并累加 fine+=P*coarse。
             * @param[in] t 映射。
             * @param[in] coarse 粗层输入。
             * @param[in,out] fine 细层输入输出。
             * @pre 同设备 global 向量，维度匹配且不别名。
             * @note 无返回值。
             * @code
             * prolongAggregates(t,ec,x);
             * @endcode
             */
            template <linalg::Scalar T>
            void prolongAggregates(const AggregateTransfer& t, const Vector<T>& coarse, Vector<T>& fine);
            /*!
             * @brief GPU 部分主元 LU，阈值为 64*epsilon(double)*max(abs(A))。
             * @param[in] a 规范方阵。
             * @pre 非空且阶数 <=64。
             * @return 因子；奇异或非有限因子标记为失败。
             * @code
             * auto coarse=factorCoarse(a);
             * @endcode
             */
            CoarseFactor factorCoarse(const CsrMatrix<double>& a);
            /*!
             * @brief GPU 主元置换及三角求解，覆盖解。
             * @param[in] factor 因子。
             * @param[in] rhs 右端。
             * @param[out] x 输出。
             * @pre 因子成功，维度匹配，同设备 global；rhs 可与 x 别名。
             * @note 无返回值。
             * @code
             * solveCoarse(factor,b,x);
             * @endcode
             */
            template <linalg::Scalar T>
            void solveCoarse(const CoarseFactor& factor, const Vector<T>& rhs, Vector<T>& x);
            /*!
             * @brief 在 GPU 上转换矩阵数值与索引类型，不排序、不改变结构。
             * @param[in] a 原生 double/int 方阵。
             * @pre 当前设备正确，维度可由 I 表示。
             * @return 转换后的 global 矩阵。
             * @code
             * auto typed=fromNativeMatrix<float,int>(a);
             * @endcode
             */
            template <linalg::Scalar T, CsrIndex I>
            CsrMatrix<T, I> fromNativeMatrix(const CsrMatrix<double>& a);
            /*!
             * @brief 在 GPU 上转换为参考算法的 double/int 存储，检查索引容量。
             * @param[in] a 输入方阵。
             * @pre global，当前设备正确，rows<INT_MAX、nnz<=INT_MAX/2。
             * @return 原生矩阵。
             * @code
             * auto native=toNativeMatrix(a);
             * @endcode
             */
            template <linalg::Scalar T, CsrIndex I>
            CsrMatrix<double> toNativeMatrix(const CsrMatrix<T, I>& a);
        } // namespace multigrid
    } // namespace
} // namespace emberfield

namespace emberfield {
    namespace {
        namespace multigrid {
            using algorithms::multigrid::Cycle;
            using algorithms::multigrid::CycleOperations;
            using algorithms::multigrid::executeCycle;
        } // namespace multigrid
    } // namespace
} // namespace emberfield

/**
 * @brief 实现 GPU 两阶段匹配、图收缩、单点吸收、直接 Galerkin 归并、传输与粗层 LU。
 * @details 数值算法参考用户的非公开 YHAMG-GPU，保留匹配哈希与 GPU 阶段顺序。
 */

namespace emberfield {
    namespace {
        namespace multigrid {
            /**
             * @brief 封装仅依赖 GPU 数组的 setup 与传输内核。
             */
            namespace {
                using Key = unsigned long long;
                using Matrix = CsrMatrix<double>;
                constexpr int block = 256;

                /*!
                 * @brief 检查 CUDA 错误。

                 * @param[in] status 返回码。

                 * @param[in] operation 操作名。
                 * @pre 无额外约束。

                 * @note 无返回值。

                 * @code
                 * checkCuda(cudaGetLastError(),"kernel");
                 * @endcode
                 */
                void checkCuda(cudaError_t status, const char* operation) {
                    if (status != cudaSuccess) {
                        throw CudaError(status, operation);
                    }
                }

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
                 * @brief 组合 global 缓冲区，保留最大工作容量；不承载矩阵语义。
                 * @code
                 * WorkspaceBuffer<int> buffer(10); buffer.reserve(20);
                 * @endcode
                 */
                template <BufferElement T>
                struct WorkspaceBuffer {
                    CudaBuffer<T> buffer_; //!< 工作存储及其生命周期。
                    /*!
                     * @brief 分配容量。
                     * @param[in] n 容量。
                     * @pre 当前设备有效。
                     * @note 无返回值。
                     * @code
                     * WorkspaceBuffer<int>
                     * b(4);
                     * @endcode
                     */
                    explicit WorkspaceBuffer(size_t n = 0) : buffer_(n) {}
                    /*!
                     * @brief 按需增长。
                     * @param[in] n 所需容量。
                     * @pre 无异步访问。
                     * @note 无返回值。
                     * @code
                     * b.reserve(8);
                     * @endcode
                     */
                    void reserve(size_t n) {
                        if (n > buffer_.size()) {
                            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::WorkspaceBuffer::grow",
                                                        emberfield::NvtxColor::Magenta);
                            buffer_ = CudaBuffer<T>(n);
                        }
                    }
                    /**
                     * @brief 获取设备地址，无参数、无额外约束。
                     * @return 地址。
                     * @code
                     * b.data();
                     * @endcode
                     */
                    T* data() { return buffer_.data(); }
                    /**
                     * @brief 获取只读地址，无参数、无额外约束。
                     * @return 地址。
                     * @code
                     * b.data();
                     * @endcode
                     */
                    const T* data() const { return buffer_.data(); }
                    /**
                     * @brief 查询容量字节数，无参数、无额外约束。
                     * @return 字节数。
                     * @code
                     * b.bytes();
                     * @endcode
                     */
                    size_t bytes() const { return buffer_.sizeBytes(); }
                };
                /**
                 * @brief 组合排序、归并、匹配、成员表及扫描缓存，跨层复用最大容量。
                 * @details 仅成员临时快照在吸收时与最终映射交换所有权；不持有矩阵或层次。
                 * @code
                 * Workspace workspace(false);
                 * @endcode
                 */
                struct Workspace {
                    WorkspaceBuffer<Key> inputKeys_, //!< 输入粗层坐标键。
                        sortedKeys_, //!< 按键排序后的坐标。
                        uniqueKeys_; //!< 压缩重复项后的坐标。
                    WorkspaceBuffer<double> inputValues_, //!< 待排序的坐标数值。
                        sortedValues_, //!< 按坐标重排的数值。
                        uniqueValues_, //!< 按唯一坐标归并后的数值。
                        maximum_; //!< 各行最大非对角连接强度。
                    WorkspaceBuffer<int> count_, //!< 设备侧计数工作区。
                        mate_, //!< 各节点的匹配伙伴。
                        proposal_, //!< 各节点本轮提议的目标。
                        flags_, //!< 用于前缀扫描的标志。
                        prefix_; //!< 标志的前缀计数。
                    WorkspaceBuffer<int> sizes_, //!< 各聚集体的成员数。
                        memberSlots_, //!< 每个聚集体的固定成员槽。
                        nextMap_; //!< 一次吸收后所用的映射快照。
                    WorkspaceBuffer<double> proposalWeight_; //!< 单点提议强度。
                    WorkspaceBuffer<unsigned char> scratch_; //!< CUB 临时存储。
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
                        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::Workspace::scalar",
                                                    emberfield::NvtxColor::Magenta);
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
                        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::Workspace::scan",
                                                    emberfield::NvtxColor::Magenta);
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
                        checkCuda(cudaMemset(rowOffsets.data(), 0, (size_t(rows) + 1) * sizeof(int)),
                                  "AMG empty graph");
                        return emberfield::makeDeviceCsr(rows, rows, std::move(rowOffsets), std::move(columnIndices),
                                                         std::move(entries));
                    }
                    const int bits = workspace.bits(rows), endBit = bits + columnBits(rows);
                    size_t bytes = 0;
                    {
                        EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::compress/sort");
                        checkCuda(operators::reduction::sortPairs(
                                      nullptr, bytes, workspace.inputKeys_.data(), workspace.sortedKeys_.data(),
                                      workspace.inputValues_.data(), workspace.sortedValues_.data(), nnz, 0, endBit),
                                  "AMG sort size");
                        workspace.scratch_.reserve(bytes);
                        checkCuda(operators::reduction::sortPairs(
                                      workspace.scratch_.data(), bytes, workspace.inputKeys_.data(),
                                      workspace.sortedKeys_.data(), workspace.inputValues_.data(),
                                      workspace.sortedValues_.data(), nnz, 0, endBit),
                                  "AMG sort");
                    }
                    bytes = 0;

                    Key* uniqueKeys = workspace.compact_ ? workspace.inputKeys_.data() : workspace.uniqueKeys_.data();
                    double* uniqueValues =
                        workspace.compact_ ? workspace.inputValues_.data() : workspace.uniqueValues_.data();
                    {
                        EMBERFIELD_NVTX_SCOPE("emberfield::multigrid::compress/reduceByKey");
                        checkCuda(operators::reduction::reduceByKey(nullptr, bytes, workspace.sortedKeys_.data(),
                                                                    uniqueKeys, workspace.sortedValues_.data(),
                                                                    uniqueValues, workspace.count_.data(), maximum,
                                                                    nnz),
                                  "AMG reduce size");
                        workspace.scratch_.reserve(bytes);
                        checkCuda(operators::reduction::reduceByKey(workspace.scratch_.data(), bytes,
                                                                    workspace.sortedKeys_.data(), uniqueKeys,
                                                                    workspace.sortedValues_.data(), uniqueValues,
                                                                    workspace.count_.data(), maximum, nnz),
                                  "AMG reduce");
                    }
                    int unique = workspace.scalar();
                    CudaBuffer<int> rowOffsets(size_t(rows) + 1), columnIndices(unique);
                    CudaBuffer<double> entries(unique);
                    workspace.flags_.reserve(size_t(rows) + 1);
                    checkCuda(cudaMemset(workspace.flags_.data(), 0, (size_t(rows) + 1) * sizeof(int)),
                              "AMG row counts");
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
                Matrix galerkin(const Matrix& a, const int* map, int rows, Workspace& workspace) {
                    EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::galerkin", emberfield::NvtxColor::Magenta);
                    int nnz = int(a.nonZeroCount());
                    workspace.entries(nnz);
                    operators::aggregation::mapEntries(int(a.rowCount()), a.rowOffsets().deviceData(),
                                                       a.columnIndices().deviceData(), a.values().deviceData(), map,
                                                       workspace.inputKeys_.data(), workspace.inputValues_.data(),
                                                       workspace.bits(rows));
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
                    EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::validateMatrix",
                                                emberfield::NvtxColor::Magenta);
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
                                                     a.values().deviceData(), workspace.maximum_.data(), threshold,
                                                     nullptr, nullptr, workspace.flags_.data(), workspace.bits(n));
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
                                                     g.values().deviceData(), map, workspace.flags_.data(), nullptr,
                                                     nullptr, workspace.bits(rows));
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
                    checkCuda(cudaMemset(workspace.sizes_.data(), 0, (size_t(coarse) + 1) * sizeof(int)),
                              "AMG member sizes");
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
                    WorkspaceBuffer<int> second(first);
                    t.coarseRows_ = pair(contracted, matchingRounds, second.data(), workspace);
                    operators::aggregation::compose(n, t.aggregate_.data(), second.data());
                    members(n, t.coarseRows_, t.aggregate_.data(), workspace);
                    if (absorbSingletons) {
                        workspace.proposal_.reserve(n);
                        workspace.proposalWeight_.reserve(n);
                        if (workspace.nextMap_.buffer_.size() != size_t(n)) {
                            workspace.nextMap_.buffer_ = CudaBuffer<int>(n);
                        }
                        algorithms::solver::absorbSingletons(
                            n, t.coarseRows_, graph.rowOffsets().deviceData(), graph.columnIndices().deviceData(),
                            graph.values().deviceData(), t.aggregate_.data(), workspace.nextMap_.data(),
                            workspace.sizes_.data(), workspace.memberSlots_.data(), workspace.proposal_.data(),
                            workspace.proposalWeight_.data());
                        int coarse = t.coarseRows_;
                        workspace.flags_.reserve(size_t(coarse) + 1);
                        workspace.prefix_.reserve(size_t(coarse) + 1);
                        operators::aggregation::occupied(coarse, workspace.sizes_.data(), workspace.flags_.data());
                        workspace.scan(workspace.flags_.data(), workspace.prefix_.data(), coarse + 1);
                        operators::aggregation::compose(n, t.aggregate_.data(), workspace.prefix_.data());
                        checkCuda(cudaMemcpy(&t.coarseRows_, workspace.prefix_.data() + coarse, sizeof(int),
                                             cudaMemcpyDeviceToHost),
                                  "AMG absorbed count");
                        members(n, t.coarseRows_, t.aggregate_.data(), workspace);
                    }
                    t.members_ = CudaBuffer<int>(n);
                    t.offsets_ = CudaBuffer<int>(size_t(t.coarseRows_) + 1);
                    workspace.scan(workspace.sizes_.data(), t.offsets_.data(), t.coarseRows_ + 1);
                    operators::aggregation::packMembers(t.coarseRows_, workspace.sizes_.data(),
                                                        workspace.memberSlots_.data(), t.offsets_.data(),
                                                        t.members_.data(), histogram);
                    return t;
                }


            } // namespace

            /**
             * @brief 独占工作区，不含 AMG 的层次和控制逻辑。
             * @code
             * GpuAggregation::Impl impl(false);
             * @endcode
             */
            struct GpuAggregation::Impl {
                Workspace workspace_; //!< 可复用 CUB 及匹配缓冲区。
                int device_; //!< 创建时的设备。
                explicit Impl(bool compact) : workspace_(compact) {
                    checkCuda(cudaGetDevice(&device_), "AMG workspace device");
                }
            };
            GpuAggregation::GpuAggregation(bool compactKeys) : impl_(std::make_unique<Impl>(compactKeys)) {}
            GpuAggregation::~GpuAggregation() = default;
            CsrMatrix<double> GpuAggregation::canonical(const CsrMatrix<double>& a) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::GpuAggregation::canonical",
                                            emberfield::NvtxColor::Magenta);
                linalg::detail::OperationScope scope(impl_->device_);
                if (!a.rowCount() || a.rowCount() >= size_t(INT_MAX) || a.rowCount() != a.columnCount() ||
                    a.nonZeroCount() > size_t(INT_MAX / 2) || a.rowOffsets().deviceId() != impl_->device_) {
                    throw std::invalid_argument("AMG requires nonempty square int32-capacity CSR on workspace device");
                }
                auto& workspace = impl_->workspace_;
                checkCuda(cudaMemset(workspace.count_.data(), 0, sizeof(int)), "CSR canonical flag");
                operators::aggregation::checkCanonical(int(a.rowCount()), int(a.nonZeroCount()),
                                                       a.rowOffsets().deviceData(), a.columnIndices().deviceData(),
                                                       a.values().deviceData(), workspace.count_.data());
                const int state = workspace.scalar();
                if (state & 2) {
                    throw std::invalid_argument("AMG invalid CSR or nonfinite coefficient");
                }
                return state == 0 ? a : multigrid::galerkin(a, nullptr, int(a.rowCount()), workspace);
            }
            void GpuAggregation::validate(const CsrMatrix<double>& a) {
                linalg::detail::OperationScope scope(impl_->device_);
                validateMatrix(a, impl_->workspace_);
            }
            CsrMatrix<double> GpuAggregation::strength(const CsrMatrix<double>& a, double threshold) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::GpuAggregation::strength",
                                            emberfield::NvtxColor::Magenta);
                if (!std::isfinite(threshold) || threshold < 0 || threshold > 1) {
                    throw std::invalid_argument("Invalid strength threshold");
                }
                linalg::detail::OperationScope scope(impl_->device_);
                validateMatrix(a, impl_->workspace_);
                return strengthGraph(a, threshold, impl_->workspace_);
            }
            AggregateTransfer GpuAggregation::aggregate(const CsrMatrix<double>& graph, int rounds,
                                                        bool absorbSingletons) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::GpuAggregation::aggregate",
                                            emberfield::NvtxColor::Magenta);
                if (rounds < 1 || rounds > 8 || !graph.rowCount()) {
                    throw std::invalid_argument("Invalid matching configuration");
                }
                linalg::detail::OperationScope scope(impl_->device_);
                CudaBuffer<int> histogram(4);
                checkCuda(cudaMemset(histogram.data(), 0, 4 * sizeof(int)), "AMG histogram");
                auto transfer = aggregateImpl(graph, rounds, absorbSingletons, impl_->workspace_, histogram.data());
                histogram.copyToHost(transfer.histogram_);
                checkCuda(cudaGetLastError(), "AMG aggregation");
                return transfer;
            }
            CsrMatrix<double> GpuAggregation::galerkin(const CsrMatrix<double>& a, const AggregateTransfer& t) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::GpuAggregation::galerkin",
                                            emberfield::NvtxColor::Magenta);
                if (a.rowCount() != size_t(t.fineRows_) || t.coarseRows_ < 1) {
                    throw std::invalid_argument("AMG transfer dimension mismatch");
                }
                linalg::detail::OperationScope scope(impl_->device_);
                return multigrid::galerkin(a, t.aggregate_.data(), t.coarseRows_, impl_->workspace_);
            }
            /*!
             * @brief 验证传输向量的设备、维度、策略及非别名约束。
             * @param[in] t 传输。
             * @param[in] f 细向量。
             * @param[in] c 粗向量。
             * @pre 映射由本模块生成。
             * @note 无返回值。
             * @code
             * validateTransfer(t,f,c);
             * @endcode
             */
            template <linalg::Scalar T>
            void validateTransfer(const AggregateTransfer& t, const Vector<T>& f, const Vector<T>& c) {
                if (f.size() != size_t(t.fineRows_) || c.size() != size_t(t.coarseRows_) ||
                    f.deviceId() != t.aggregate_.deviceId() || c.deviceId() != t.aggregate_.deviceId() ||
                    f.memoryType() != MemoryType::Global || c.memoryType() != MemoryType::Global ||
                    f.data() == c.data()) {
                    throw std::invalid_argument("Invalid aggregate transfer vectors");
                }
            }
            template <linalg::Scalar T>
            void restrictAggregates(const AggregateTransfer& t, const Vector<T>& fine, Vector<T>& coarse) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::restrictAggregates",
                                            emberfield::NvtxColor::Magenta);
                validateTransfer(t, fine, coarse);
                linalg::detail::OperationScope scope(t.aggregate_.deviceId());
                operators::aggregation::restrictKernel(t.coarseRows_, t.offsets_.data(), t.members_.data(),
                                                       fine.deviceData(), coarse.deviceData());
                checkCuda(cudaGetLastError(), "AMG restriction");
                checkCuda(cudaDeviceSynchronize(), "AMG restriction completion");
            }
            template <linalg::Scalar T>
            void prolongAggregates(const AggregateTransfer& t, const Vector<T>& coarse, Vector<T>& fine) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::prolongAggregates", emberfield::NvtxColor::Magenta);
                validateTransfer(t, fine, coarse);
                linalg::detail::OperationScope scope(t.aggregate_.deviceId());
                operators::aggregation::prolongKernel(t.fineRows_, t.aggregate_.data(), coarse.deviceData(),
                                                      fine.deviceData());
                checkCuda(cudaGetLastError(), "AMG prolongation");
                checkCuda(cudaDeviceSynchronize(), "AMG prolongation completion");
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
                operators::aggregation::factor(result.rows_, a.rowOffsets().deviceData(),
                                               a.columnIndices().deviceData(), a.values().deviceData(),
                                               result.lu_.data(), result.pivots_.data(), bad.data());
                int flag{};
                bad.copyToHost(std::span<int>(&flag, 1));
                result.singular_ = flag != 0;
                result.factored_ = !result.singular_;
                checkCuda(cudaGetLastError(), "AMG coarse factor");
                return result;
            }
            template <linalg::Scalar T>
            void solveCoarse(const CoarseFactor& factor, const Vector<T>& rhs, Vector<T>& x) {
                EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::multigrid::solveCoarse", emberfield::NvtxColor::Magenta);
                if (!factor.factored_ || rhs.size() != size_t(factor.rows_) || x.size() != rhs.size() ||
                    rhs.deviceId() != factor.lu_.deviceId() || x.deviceId() != factor.lu_.deviceId() ||
                    rhs.memoryType() != MemoryType::Global || x.memoryType() != MemoryType::Global) {
                    throw std::invalid_argument("Invalid GPU coarse solve");
                }
                linalg::detail::OperationScope scope(factor.lu_.deviceId());
                operators::aggregation::triangular(factor.rows_, factor.lu_.data(), factor.pivots_.data(),
                                                   rhs.deviceData(), x.deviceData());
                checkCuda(cudaGetLastError(), "AMG coarse solve");
                checkCuda(cudaDeviceSynchronize(), "AMG coarse completion");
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
                    operators::aggregation::convert(columnIndices.size(), a.columnIndices().deviceData(),
                                                    columnIndices.data());
                    operators::aggregation::convert(entries.size(), a.values().deviceData(), entries.data());
                }
                checkCuda(cudaGetLastError(), "AMG matrix conversion");
                return emberfield::makeDeviceCsr(a.rowCount(), a.columnCount(), std::move(rowOffsets),
                                                 std::move(columnIndices), std::move(entries));
            }
            template <linalg::Scalar T, CsrIndex I>
            CsrMatrix<double> toNativeMatrix(const CsrMatrix<T, I>& a) {
                return convertMatrix<double, int>(a);
            }
            template <linalg::Scalar T, CsrIndex I>
            CsrMatrix<T, I> fromNativeMatrix(const CsrMatrix<double>& a) {
                return convertMatrix<T, I>(a);
            }
#define EMBERFIELD_TRANSFER(T)                                                                                         \
    template void restrictAggregates<T>(const AggregateTransfer&, const Vector<T>&, Vector<T>&);                       \
    template void prolongAggregates<T>(const AggregateTransfer&, const Vector<T>&, Vector<T>&);                        \
    template void solveCoarse<T>(const CoarseFactor&, const Vector<T>&, Vector<T>&);
            EMBERFIELD_TRANSFER(float)
            EMBERFIELD_TRANSFER(double)
#undef EMBERFIELD_TRANSFER
#define EMBERFIELD_CONVERSION(T, I)                                                                                    \
    template CsrMatrix<double> toNativeMatrix<T, I>(const CsrMatrix<T, I>&);                                           \
    template CsrMatrix<T, I> fromNativeMatrix<T, I>(const CsrMatrix<double>&);
            EMBERFIELD_CONVERSION(float, int)
            EMBERFIELD_CONVERSION(double, int)
            EMBERFIELD_CONVERSION(float, std::int64_t)
            EMBERFIELD_CONVERSION(double, std::int64_t)
#undef EMBERFIELD_CONVERSION
        } // namespace multigrid
    } // namespace
} // namespace emberfield

namespace emberfield {
    /**
     * @brief 组合一层运算、独立前后平滑器及传输缓存。
     * @code
     * Level level(a);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct Amg<T, I>::Level {
        linalg::IterationContext<T, I> context_; //!< 本层矩阵运算。
        Vector<T> rhs_, //!< 本层右端项。
            x_, //!< 本层近似解。
            residual_; //!< 本层残差工作向量。
        std::unique_ptr<Smoother<T, I>> pre_, //!< 前平滑器。
            post_; //!< 后平滑器。
        std::unique_ptr<multigrid::AggregateTransfer> transfer_; //!< 到下一层的传输。
        /*!
         * @brief 分配层缓存。
         * @param[in] a 矩阵。
         * @pre 当前设备正确。
         * @note 无返回值。
         * @code
         * Level l(a);
         * @endcode
         */
        explicit Level(const CsrMatrix<T, I>& a) :
            context_(a), rhs_(a.rowCount()), x_(a.rowCount()), residual_(a.rowCount()) {}
    };
    /**
     * @brief 完整层次的事务性所有者。
     * @code
     * State state;
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct Amg<T, I>::State {
        std::vector<std::unique_ptr<Level>> levels_; //!< 从细到粗层次。
        std::vector<AmgLevelStatistics> statistics_; //!< 层规模与聚合统计。
        std::vector<std::size_t> visits_; //!< 最近循环访问数。
        multigrid::CoarseFactor factor_; //!< GPU 粗层因子。
        std::unique_ptr<Smoother<T, I>> fallback_; //!< 粗层固定 Jacobi。
        std::string stopReason_, //!< 停止构造层次的原因。
            coarseSolver_; //!< 最粗层所用求解路径。
    };
    /**
     * @brief 非拥有适配器，将独立层运算交给循环调度。
     * @code
     * CycleAdapter adapter{state}; multigrid::executeCycle(AmgCycle::V,0,adapter);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct Amg<T, I>::CycleAdapter {
        State& state_; //!< apply 期间的有效状态。
        /*!
         * @brief 判定粗层。
         * @param[in] d 层号。
         * @pre 层号有效。
         * @return 是否最粗层。
         * @code
         * adapter.isCoarsest(0);
         * @endcode
         */
        bool isCoarsest(std::size_t d) const { return d + 1 == state_.levels_.size(); }
        /*!
         * @brief 记录访问。
         * @param[in] d 层号。
         * @pre 层号有效。
         * @note 无返回值。
         * @code
         * adapter.begin(0);
         * @endcode
         */
        void begin(std::size_t d) { ++state_.visits_[d]; }
        /*!
         * @brief 清零初值。
         * @param[in] d 层号。
         * @pre 层号有效。
         * @note 无返回值。
         * @code
         * adapter.clear(0);
         * @endcode
         */
        void clear(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::clear", emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            l.context_.clear(l.x_);
        }
        /*!
         * @brief 调用独立粗层 LU 或保留初值的固定 Jacobi。
         * @param[in] d 最粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.coarseSolve(d);
         * @endcode
         */
        void coarseSolve(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::coarseSolve",
                                        emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            if (state_.factor_.factored_) {
                multigrid::solveCoarse(state_.factor_, l.rhs_, l.x_);
            }
            else {
                state_.fallback_->apply(l.rhs_, l.x_);
            }
        }
        /*!
         * @brief 前平滑。
         * @param[in] d 非粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.preSmooth(0);
         * @endcode
         */
        void preSmooth(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::preSmooth",
                                        emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            if (l.pre_) {
                l.pre_->apply(l.rhs_, l.x_);
            }
        }
        /*!
         * @brief 后平滑。
         * @param[in] d 非粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.postSmooth(0);
         * @endcode
         */
        void postSmooth(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::postSmooth",
                                        emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            if (l.post_) {
                l.post_->apply(l.rhs_, l.x_);
            }
        }
        /*!
         * @brief F 嵌套初值所需的原右端限制。
         * @param[in] d 非粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.restrictRhs(0);
         * @endcode
         */
        void restrictRhs(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictRhs",
                                        emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            multigrid::restrictAggregates(*l.transfer_, l.rhs_, state_.levels_[d + 1]->rhs_);
        }
        /*!
         * @brief 分别调用残差和限制，构造粗层误差右端。
         * @param[in] d 非粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.restrictResidual(0);
         * @endcode
         */
        void restrictResidual(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::restrictResidual",
                                        emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            l.context_.residual(l.rhs_, l.x_, l.residual_);
            multigrid::restrictAggregates(*l.transfer_, l.residual_, state_.levels_[d + 1]->rhs_);
        }
        /*!
         * @brief 延拓累加粗解，F 覆盖初值前由调度器先清零。
         * @param[in] d 非粗层。
         * @pre 状态完整。
         * @note 无返回值。
         * @code
         * adapter.prolong(0);
         * @endcode
         */
        void prolong(std::size_t d) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::CycleAdapter::prolong", emberfield::NvtxColor::Magenta);
            auto& l = *state_.levels_[d];
            multigrid::prolongAggregates(*l.transfer_, state_.levels_[d + 1]->x_, l.x_);
        }
    };

    template <linalg::Scalar T, CsrIndex I>
    Amg<T, I>::Amg(AmgOptions<T> options, SmootherFactory factory) : options_(options), factory_(std::move(factory)) {
        if (options.maxLevels_ < 1 || options.maxLevels_ > 20 || options.coarseRows_ < 1 || options.coarseRows_ > 64 ||
            options.matchingRounds_ < 1 || options.matchingRounds_ > 8 || options.preSweeps_ < 0 ||
            options.postSweeps_ < 0 || options.coarseSweeps_ < 1 || !std::isfinite(options.strengthThreshold_) ||
            options.strengthThreshold_ < 0 || options.strengthThreshold_ > 1 || !std::isfinite(options.jacobiWeight_) ||
            options.jacobiWeight_ <= 0 || options.jacobiWeight_ >= 2 ||
            (options.cycle_ != AmgCycle::V && options.cycle_ != AmgCycle::W && options.cycle_ != AmgCycle::F)) {
            throw std::invalid_argument("Invalid AMG options");
        }
    }
    template <linalg::Scalar T, CsrIndex I>
    void Amg<T, I>::setup(const CsrMatrix<T, I>& matrix) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::setup", emberfield::NvtxColor::Magenta);
        iteration::validateMatrix(matrix);
        linalg::detail::OperationScope scope(matrix.rowOffsets().deviceId());
        auto next = std::make_unique<State>();
        multigrid::GpuAggregation operations(options_.compactSortKeys_);
        auto global = matrix;
        global.changeMemoryType(GlobalMemory{});
        auto native = operations.canonical(multigrid::toNativeMatrix(global));
        for (int depth = 0;; ++depth) {
            EMBERFIELD_NVTX_SCOPE("emberfield::Amg::setup/level");
            operations.validate(native);
            auto typed = multigrid::fromNativeMatrix<T, I>(native);
            // 迭代精度下也须存在有限倒数，防止 double 转 float 产生非法对角。
            (void)linalg::inverseDiagonal(typed);
            auto level = std::make_unique<Level>(typed);
            next->statistics_.push_back({native.rowCount(), native.nonZeroCount(), {}});
            if (native.rowCount() <= size_t(options_.coarseRows_)) {
                next->stopReason_ = "coarse size";
                next->levels_.push_back(std::move(level));
                break;
            }
            if (depth + 1 == options_.maxLevels_) {
                next->stopReason_ = "level limit";
                next->levels_.push_back(std::move(level));
                break;
            }
            auto graph = operations.strength(native, double(options_.strengthThreshold_));
            if (!graph.nonZeroCount()) {
                next->stopReason_ = "empty strength graph";
                next->levels_.push_back(std::move(level));
                break;
            }
            auto transfer = operations.aggregate(graph, options_.matchingRounds_, options_.absorbSingletons_);
            if (transfer.coarseRows_ >= transfer.fineRows_) {
                next->stopReason_ = "no contraction";
                next->levels_.push_back(std::move(level));
                break;
            }
            auto coarse = operations.galerkin(native, transfer);
            next->statistics_.back().aggregateSizes_ = transfer.histogram_;
            level->transfer_ = std::make_unique<multigrid::AggregateTransfer>(std::move(transfer));
            if (options_.preSweeps_) {
                level->pre_ = makeSmoother(typed, options_.preSweeps_);
            }
            if (options_.postSweeps_) {
                level->post_ = makeSmoother(typed, options_.postSweeps_);
            }
            next->levels_.push_back(std::move(level));
            native = std::move(coarse);
        }
        if (native.rowCount() <= 64) {
            next->factor_ = multigrid::factorCoarse(native);
        }
        if (next->factor_.factored_) {
            next->coarseSolver_ = "pivoted GPU LU";
        }
        else {
            next->coarseSolver_ = next->factor_.singular_ ? "Jacobi (singular LU)" : "Jacobi (coarsening stopped)";
            next->fallback_ = std::make_unique<Jacobi<T, I>>(options_.coarseSweeps_, options_.jacobiWeight_);
            next->fallback_->setup(next->levels_.back()->context_.matrix());
        }
        next->visits_.resize(next->levels_.size());
        state_ = std::move(next);
    }
    template <linalg::Scalar T, CsrIndex I>
    void Amg<T, I>::apply(const Vector<T>& rhs, Vector<T>& x) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::apply", emberfield::NvtxColor::Magenta);
        if (!state_) {
            throw std::logic_error("AMG requires setup");
        }
        auto& first = *state_->levels_.front();
        iteration::validateVectors(first.x_.size(), first.x_.deviceId(), rhs, x);
        linalg::detail::OperationScope scope(first.x_.deviceId());
        first.rhs_.copyDataFrom(rhs);
        std::fill(state_->visits_.begin(), state_->visits_.end(), 0);
        CycleAdapter adapter{*state_};
        multigrid::executeCycle(options_.cycle_, 0, adapter, true);
        x.copyDataFrom(first.x_);
    }
    template <linalg::Scalar T, CsrIndex I>
    std::size_t Amg<T, I>::levelCount() const noexcept {
        return state_ ? state_->levels_.size() : 0;
    }
    template <linalg::Scalar T, CsrIndex I>
    const std::vector<AmgLevelStatistics>& Amg<T, I>::levelStatistics() const {
        return state().statistics_;
    }
    template <linalg::Scalar T, CsrIndex I>
    const std::string& Amg<T, I>::stopReason() const {
        return state().stopReason_;
    }
    template <linalg::Scalar T, CsrIndex I>
    const std::string& Amg<T, I>::coarseSolver() const {
        return state().coarseSolver_;
    }
    template <linalg::Scalar T, CsrIndex I>
    const std::vector<std::size_t>& Amg<T, I>::lastCycleVisits() const {
        return state().visits_;
    }
    template <linalg::Scalar T, CsrIndex I>
    std::unique_ptr<Smoother<T, I>> Amg<T, I>::makeSmoother(const CsrMatrix<T, I>& a, int sweeps) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Amg<T, I>::makeSmoother", emberfield::NvtxColor::Magenta);
        auto smoother = factory_ ? factory_() : std::make_unique<Jacobi<T, I>>(sweeps, options_.jacobiWeight_);
        if (!smoother) {
            throw std::invalid_argument("AMG smoother factory returned null");
        }
        smoother->setup(a);
        return smoother;
    }
    template <linalg::Scalar T, CsrIndex I>
    const typename Amg<T, I>::State& Amg<T, I>::state() const {
        if (!state_) {
            throw std::logic_error("AMG requires setup");
        }
        return *state_;
    }
    template <linalg::Scalar T, CsrIndex I>
    Amg<T, I>::~Amg() = default;
    template <linalg::Scalar T, CsrIndex I>
    Amg<T, I>::Amg(Amg&& other) noexcept = default;
    template <linalg::Scalar T, CsrIndex I>
    Amg<T, I>& Amg<T, I>::operator=(Amg&& other) noexcept = default;
    template class Amg<float, int>;
    template class Amg<double, int>;
    template class Amg<float, std::int64_t>;
    template class Amg<double, std::int64_t>;
} // namespace emberfield
