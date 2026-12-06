/**
 * @file include/Core/Operators/Vector/Iteration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在借用的矩阵计划和 BLAS 资源上提供迭代原语。
 *
 * @details 运算对象提供乘法、残差、内积、范数、向量更新和逐点 Jacobi
 * 校正。各操作复用既有设备资源，算法层在这些原语之上决定迭代步与终止。
 */
#pragma once
#include <Core/DataStructure/Execution/LibraryResources.cuh>
#include <Core/DataStructure/Execution/Views.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Dense.cuh>
#include <Core/Operators/Sparse/Spmv.cuh>
namespace emberfield::operators {
    namespace detail {
        /*!
         * @brief 在指定流启动并等待 Jacobi 逐点校正。
         *
         * @details 以每块 256 线程覆盖 n 个自由度。启动后检查 CUDA 启动状态，再同步同一流。乘积必须在本轮更新前完成。
         *
         * @param[in] n 正的自由度数。
         * @param[in] weight 松弛系数。
         * @param[in] inverse 对应 float 精度的逆对角。
         * @param[in] rhs 设备右端。
         * @param[in] product 旧解的设备矩阵乘积。
         * @param[in,out] x 原位更新的设备近似解。
         * @param[in] stream 与输入依赖一致的执行流。
         * @pre 连续数组均容纳 n 项，输出与输入独立。
         * @throws CudaError 启动或同步失败。
         */
        void launchJacobi(int n, float weight, const float* inverse, const float* rhs, const float* product, float* x,
                          cudaStream_t stream);
        /*!
         * @brief 在指定流启动并等待 Jacobi 逐点校正。
         *
         * @details 以每块 256 线程覆盖 n 个自由度。启动后检查 CUDA 启动状态，再同步同一流。乘积必须在本轮更新前完成。
         *
         * @param[in] n 正的自由度数。
         * @param[in] weight 松弛系数。
         * @param[in] inverse 对应 double 精度的逆对角。
         * @param[in] rhs 设备右端。
         * @param[in] product 旧解的设备矩阵乘积。
         * @param[in,out] x 原位更新的设备近似解。
         * @param[in] stream 与输入依赖一致的执行流。
         * @pre 连续数组均容纳 n 项，输出与输入独立。
         * @throws CudaError 启动或同步失败。
         */
        void launchJacobi(int n, double weight, const double* inverse, const double* rhs, const double* product,
                          double* x, cudaStream_t stream);
    } // namespace detail

    /**
     * @class emberfield::operators::IterationOperations
     * @brief 在已有 SpMV 资源及 BLAS 句柄上执行迭代所需的矩阵和向量原语。
     *
     * @details 组合矩阵乘法与向量原语，供迭代算法按需调用。
     *
     * @par 资源及并发
     * 对象从 IterationView 借用矩阵、句柄、可重绑描述符、流和 SpMV 临时区。构造只保存视图。
     * 持有者必须覆盖整个使用期，视图副本共享描述符和缓冲，调用者串行使用。BLAS
     * 句柄采用主机指针模式，并与计划所用流关联。
     *
     * @par 操作契约
     * 矩阵乘法与残差使用视图绑定的矩阵。其他向量操作按各自的尺寸要求执行。
     * 向量须为全局存储，非空向量属于视图设备。各方法使用调用者的输出和临时向量，
     * 入口同步行为见各方法说明。算法调用这些原语来定义迭代步骤、残差判据与终止。
     *
     * @par 使用示例
     * @code{.cpp}
     * // blas 和 resources 在 operations 的使用期间保持有效。
     * auto view = blas.borrow(resources.view());
     * emberfield::operators::IterationOperations operations(view);
     * operations.residual(rhs, x, residual);
     * const auto residualNorm = operations.norm(residual);
     * // residualNorm 可用于上层收敛判断。
     * @endcode
     *
     * @tparam T 满足 linalg::Scalar 的实数精度。
     * @tparam I 满足 CsrIndex 的结构索引类型。
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class IterationOperations {
    public:
        /*!
         * @brief 保存已有迭代资源的借用视图。
         *
         * @details 构造只复制视图，资源的有效性及设备、流的一致性由提供者保证。
         *
         * @param[in] execution 同设备的稀疏计划与主机标量模式 BLAS 视图。
         */
        explicit IterationOperations(execution::IterationView<T, I> execution) : execution_(execution) {}
        /*!
         * @brief 用绑定的稀疏计划将 y 覆盖为 A*x。
         *
         * @details 执行路径校验矩阵形状、向量设备和别名，将输入输出绑定到已有描述符，借用工作区完成同步
         * SpMV。若计划没有稀疏矩阵描述符，则同步清零输出。
         *
         * @param[in] x 长度为矩阵列数的全局设备输入。
         * @param[out] y 长度为矩阵行数的独立全局设备结果。
         * @pre 非空输入输出属于计划设备且互不交叠。
         * @throws std::invalid_argument 尺寸、设备、存储或别名校验失败。
         * @throws std::runtime_error 库计算或设备操作失败。
         */
        void multiply(const Vector<T>& x, Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::multiply",
                                        emberfield::NvtxColor::Cyan);
            operators::multiply(execution_.sparse_, x, y);
        }
        /*!
         * @brief 用当前近似解直接重算真实残差。
         *
         * @details 先检查右端存储与长度，拒绝非空右端和输出同址。随后依次在 out 中覆盖 A*x、变号、加回
         * rhs。各阶段复用同一输出及已有的库资源。若某一阶段失败，out 可能保留中间结果。
         *
         * @param[in] rhs 矩阵行空间的当前右端。
         * @param[in] x 矩阵列空间的当前近似解。
         * @param[out] out 独立的可写残差向量。
         * @pre 输入和输出满足 multiply 与 axpy 的尺寸和设备契约。
         * @throws std::invalid_argument 形状、设备、存储或别名校验失败。
         * @throws std::length_error 元素数超出 BLAS 计数范围。
         * @throws std::runtime_error 库或设备操作失败。
         */
        void residual(const Vector<T>& rhs, const Vector<T>& x, Vector<T>& out) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::residual",
                                        emberfield::NvtxColor::Cyan);
            validate(rhs);
            if (rhs.size() != out.size() || (rhs.size() && rhs.data() == out.data())) {
                throw std::invalid_argument("Residual shape or alias mismatch");
            }
            multiply(x, out);
            scale(T(-1), out);
            axpy(T(1), rhs, out);
        }
        /*!
         * @brief 在资源所属设备上把工作向量清零。
         *
         * @details
         * 校验全局存储后进入资源所属设备作用域。非空时按元素数换算字节，通过清零辅助函数在默认流执行并等待，空向量没有写入。
         *
         * @param[out] x 待清零的全局设备向量。
         * @throws std::invalid_argument 存储类型或非空向量的设备不匹配。
         * @throws std::length_error 清零字节数不可表示。
         * @throws CudaError CUDA 操作失败。
         */
        void clear(Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::clear",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            detail::zero(x.deviceData(), x.size());
        }
        /*!
         * @brief 将向量内容复制到已分配的目标向量。
         *
         * @details 校验两者的全局存储和设备，再由 Vector 的数据复制接口检查容量并写回，目标保留已有存储。
         *
         * @param[in] source 只读设备输入。
         * @param[out] target 等长的设备目标。
         * @throws std::invalid_argument 容量、存储类型或设备不匹配。
         * @throws CudaError CUDA 复制失败。
         */
        void copy(const Vector<T>& source, Vector<T>& target) {
            validate(source);
            validate(target);
            target.copyDataFrom(source);
        }

        /*!
         * @brief 同步将 alpha*x 累加到 y。
         *
         * @details 先检查两向量的全局存储、所属设备及长度。空向量直接返回。其余情况核对 int 计数范围，借用 BLAS
         * 句柄执行单位步长 AXPY，返回前等待关联流。
         *
         * @param[in] alpha 主机缩放系数。
         * @param[in] x 连续全局设备输入。
         * @param[in,out] y 参与累加的目标向量。
         * @pre 非空向量属于计划设备，存储满足 AXPY 的别名要求。
         * @throws std::invalid_argument 向量布局或形状不匹配。
         * @throws std::length_error 超出库计数范围。
         * @throws std::runtime_error 库或设备执行失败。
         */
        void axpy(T alpha, const Vector<T>& x, Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::axpy",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            validate(y);
            if (x.size() != y.size()) {
                throw std::invalid_argument("AXPY shape mismatch");
            }
            if (x.empty()) {
                return;
            }
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            dense::blasAxpy(execution_.blas_, detail::librarySize(x.size()), alpha, x.deviceData(), y.deviceData(),
                            execution_.sparse_.stream_);
        }
        /*!
         * @brief 同步原位缩放设备向量。
         *
         * @details 通过设备与存储校验后，空向量直接返回。非空路径将长度转换为 int，在借用的 BLAS
         * 句柄上原位缩放，并等待关联流。
         *
         * @param[in] alpha 主机缩放系数。
         * @param[in,out] x 连续全局设备向量。
         * @throws std::invalid_argument 存储类型或设备不匹配。
         * @throws std::length_error 超出库计数范围。
         * @throws std::runtime_error 库或设备执行失败。
         */
        void scale(T alpha, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::scale",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            if (x.empty()) {
                return;
            }
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            dense::blasScale(execution_.blas_, detail::librarySize(x.size()), alpha, x.deviceData(),
                             execution_.sparse_.stream_);
        }
        /*!
         * @brief 返回两个连续向量的主机内积。
         *
         * @details 核对两向量的存储、设备与维度，非空时检查库计数范围。单位步长调用相应精度的 cuBLAS
         * DOT，由主机指针模式取得标量，可直接用于求解递推。
         *
         * @param[in] x 左输入向量。
         * @param[in] y 等长右输入向量。
         * @return 主机内积，两个向量均为空时为零。
         * @throws std::invalid_argument 布局或长度不匹配。
         * @throws std::length_error 超出库计数范围。
         * @throws std::runtime_error 库或设备执行失败。
         */
        T dot(const Vector<T>& x, const Vector<T>& y) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::dot",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            validate(y);
            if (x.size() != y.size()) {
                throw std::invalid_argument("Dot shape mismatch");
            }
            T result{};
            if (x.empty()) {
                return result;
            }
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            if constexpr (std::same_as<T, float>) {
                execution::check(cublasSdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1,
                                            y.deviceData(), 1, &result),
                                 "cuBLAS iteration reduction");
            }
            else {
                execution::check(cublasDdot(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1,
                                            y.deviceData(), 1, &result),
                                 "cuBLAS iteration reduction");
            }
            return result;
        }
        /*!
         * @brief 返回设备向量的主机二范数。
         *
         * @details 核对存储和设备，非空时通过指定精度的 NRM2 计算欧几里得范数。句柄使用主机指针模式写入结果。
         *
         * @param[in] x 全局设备向量。
         * @return 主机二范数，空向量时为零。
         * @throws std::invalid_argument 布局不匹配。
         * @throws std::length_error 超出库计数范围。
         * @throws std::runtime_error 库或设备执行失败。
         */
        T norm(const Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::norm",
                                        emberfield::NvtxColor::Cyan);
            validate(x);
            T result{};
            if (x.empty()) {
                return result;
            }
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            if constexpr (std::same_as<T, float>) {
                execution::check(
                    cublasSnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result),
                    "cuBLAS iteration reduction");
            }
            else {
                execution::check(
                    cublasDnrm2(execution_.blas_, detail::librarySize(x.size()), x.deviceData(), 1, &result),
                    "cuBLAS iteration reduction");
            }
            return result;
        }
        /*!
         * @brief 使用预计算乘积执行一轮加权 Jacobi 校正。
         *
         * @details 先检查四个向量的全局存储、设备和等长条件。依据同一轮旧解的 A*x
         * 计算逐点增量，使用计划关联流提交核并等待完成。调用方应在更新前准备独立的
         * product，以保持全部分量使用同一份旧解乘积。空批直接返回。
         *
         * @param[in] weight 松弛权重。
         * @param[in] inverse 与矩阵行对应的逆对角。
         * @param[in] rhs 本轮右端。
         * @param[in] product 本轮旧解的矩阵向量乘积。
         * @param[in,out] x 原位更新的近似解。
         * @pre 非空向量属于计划设备，x 与只读数组独立。
         * @throws std::invalid_argument 存储、设备或长度不匹配。
         * @throws std::length_error 超出启动计数范围。
         * @throws CudaError CUDA 启动或同步失败。
         */
        void jacobi(T weight, const Vector<T>& inverse, const Vector<T>& rhs, const Vector<T>& product, Vector<T>& x) {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::linalg::IterationOperations<T, I>::jacobi",
                                        emberfield::NvtxColor::Cyan);
            validate(inverse);
            validate(rhs);
            validate(product);
            validate(x);
            if (inverse.size() != x.size() || rhs.size() != x.size() || product.size() != x.size()) {
                throw std::invalid_argument("Jacobi shape mismatch");
            }
            if (x.empty()) {
                return;
            }
            linalg::detail::OperationScope scope(execution_.sparse_.device_);
            const int n = detail::librarySize(x.size());
            detail::launchJacobi(n, weight, inverse.deviceData(), rhs.deviceData(), product.deviceData(),
                                 x.deviceData(), execution_.sparse_.stream_);
        }


    private:
        /*!
         * @brief 检查迭代原语所需的向量存储和设备。
         *
         * @details 所有向量须使用 Global 存储，非空向量的设备编号须与执行视图一致。
         *
         * @param[in] v 待检查向量。
         * @throws std::invalid_argument 存储类型不合法或非空向量不在绑定设备上。
         */
        void validate(const Vector<T>& v) const {
            if (v.memoryType() != MemoryType::Global || (v.size() && v.deviceId() != execution_.sparse_.device_)) {
                throw std::invalid_argument("Iteration workspace requires same-device global vectors");
            }
        }
        execution::IterationView<T, I> execution_; //!< 关联矩阵、可重绑描述符、BLAS、设备流及 SpMV 暂存的借用视图。
    };
} // namespace emberfield::operators
