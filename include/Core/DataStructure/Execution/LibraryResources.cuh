/**
 * @file include/Core/DataStructure/Execution/LibraryResources.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 cuBLAS、cuSPARSE 句柄及描述符的 RAII 所有权。
 *
 * @details
 * 资源记录创建设备并在析构时选择该设备尽力释放。业务层可以持有类型化所有者并控制复用周期，运算层通过借用接口使用已准备的句柄及描述符。
 */
#pragma once
#include <Core/DataStructure/Execution/DeviceScope.cuh>
#include <Core/DataStructure/Execution/Views.cuh>
#include <concepts>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace emberfield::execution {
    /*!
     * @brief 把 CUDA Runtime 失败状态转换为异常。
     *
     * @param[in] status 运行时操作的返回值。
     * @param[in] operation 用于定位失败操作的名称。
     * @throws CudaError 状态不是 cudaSuccess。
     */
    inline void check(cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            throw CudaError(status, operation);
        }
    }

    /*!
     * @brief 把 cuBLAS 失败状态转换为带调用位置的异常。
     *
     * @param[in] status cuBLAS 操作的返回值。
     * @param[in] operation 用于定位失败操作的名称。
     * @throws std::runtime_error 状态不是 CUBLAS_STATUS_SUCCESS。
     */
    inline void check(cublasStatus_t status, const char* operation) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
        }
    }

    /*!
     * @brief 把 cuSPARSE 失败状态转换为带库错误文本的异常。
     *
     * @param[in] status cuSPARSE 操作的返回值。
     * @param[in] operation 用于定位失败操作的名称。
     * @throws std::runtime_error 状态不是 CUSPARSE_STATUS_SUCCESS。
     */
    inline void check(cusparseStatus_t status, const char* operation) {
        if (status != CUSPARSE_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
        }
    }

    /**
     * @class emberfield::execution::LibraryResource
     * @brief 独占一个在指定 CUDA 设备上创建的库句柄或描述符。
     *
     * @details 构造时记录当前线程的设备编号，内部句柄槽初始为空。具体资源创建者
     * 在同一设备上通过 address() 取得槽地址，调用与 T 对应的创建函数并检查状态。
     * 成功后使用 get() 借用句柄。资源不可复制，借用方在每次使用期间保持所有者存活。
     *
     * @par 释放与失败路径
     * 析构仅处理非空句柄，先进入创建设备作用域，再调用 Destroy。
     * 设备切换失败时跳过销毁，销毁返回值由析构忽略。成功进入设备作用域后，
     * 退出时尽力恢复析构线程原设备。所有者退出前应结束依赖该句柄的设备操作。
     * 若创建完成后的配置步骤抛出异常，已构造的成员在展开时释放已取得的资源。
     *
     * @tparam T 库句柄或描述符的指针类型。
     * @tparam Destroy 可用 T 调用的库销毁函数。
     *
     * @par 使用示例
     * @code{.cpp}
     * LibraryResource<cusparseMatDescr_t, cusparseDestroyMatDescr> resource;
     * check(cusparseCreateMatDescr(resource.address()), "cusparseCreateMatDescr");
     * const auto descriptor = resource.get();
     * // descriptor 的使用在 resource 退出作用域前结束。
     * @endcode
     */
    template <class T, auto Destroy>
        requires std::is_pointer_v<T> && std::invocable<decltype(Destroy), T>
    class LibraryResource {
    public:
        /*!
         * @brief 记录当前 CUDA 设备，准备一个空的资源槽。
         * @throws CudaError 查询当前设备失败。
         */
        LibraryResource() { check(cudaGetDevice(&device_), "cudaGetDevice"); }

        LibraryResource(const LibraryResource&) = delete; //!< 禁止复制资源所有权。
        LibraryResource& operator=(const LibraryResource&) = delete; //!< 禁止复制赋值。

        /*!
         * @brief 在创建设备上尽力销毁已取得的资源。
         *
         * @details 空槽直接结束。非空槽进入创建设备作用域后调用 Destroy。
         * 设备切换错误由析构捕获，销毁返回状态被忽略。
         *
         * @pre 所有使用借用句柄的设备操作已经完成。
         */
        ~LibraryResource() noexcept {
            if (value_) {
                try {
                    linalg::detail::OperationScope scope(device_);
                    (void)Destroy(value_);
                }
                catch (const CudaError&) {
                }
            }
        }

        /*!
         * @brief 借出供对应库创建函数写入的句柄槽。
         * @pre 句柄槽为空，当前设备与构造时一致。
         * @return 指向内部句柄槽的可写指针，所有者须覆盖创建调用。
         */
        T* address() noexcept { return &value_; }

        /*!
         * @brief 借用库句柄或描述符。
         * @return 当前存放的句柄，尚未创建时为空。
         */
        T get() const noexcept { return value_; }

    private:
        T value_{}; //!< 由对应 CUDA 库创建函数填入的独占句柄。
        int device_{}; //!< 构造时记录的设备，供析构选择。
    };

    /**
     * @class emberfield::execution::BlasHandle
     * @brief 在当前 CUDA 设备创建并持有可复用的 cuBLAS 句柄。
     *
     * @details 构造创建句柄，按需启用 CUBLAS_PEDANTIC_MATH。后续配置失败时，
     * 内部 LibraryResource 负责释放已创建的句柄。对象持有期间可顺序用于多次 BLAS 运算。
     *
     * @par 组合执行资源
     * borrow 将该句柄和已有 SparseView 组成迭代视图，供 IterationOperations 同时执行
     * 矩阵乘法和向量运算。调用者保证两类资源属于同一设备，库句柄采用主机指针模式，
     * 关联流满足运算约定。视图的有效期同时受矩阵、SpMV 资源和本对象约束。
     * 同一可写描述符的重绑及各项运算按序执行，资源释放前完成设备工作。
     *
     * @par 使用示例
     * @code{.cpp}
     * // spmvResources、x 和 y 已在当前设备准备。
     * BlasHandle blas(true);
     * const auto view = blas.borrow(spmvResources.view());
     * emberfield::operators::IterationOperations operations(view);
     * operations.multiply(x, y);
     * // 同步乘法返回后可继续使用 y。
     * @endcode
     */
    class BlasHandle {
    public:
        /*!
         * @brief 创建 cuBLAS 句柄并按需启用 pedantic 模式。
         * @param[in] pedantic 为真时设置 CUBLAS_PEDANTIC_MATH，默认沿用库配置。
         * @throws CudaError 查询当前设备失败。
         * @throws std::runtime_error cuBLAS 创建或模式设置失败。
         */
        explicit BlasHandle(bool pedantic = false) {
            check(cublasCreate(handle_.address()), "cublasCreate");
            if (pedantic) {
                check(cublasSetMathMode(handle_.get(), CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
            }
        }

        /*!
         * @brief 取得供 Core BLAS 运算借用的底层句柄。
         * @return cuBLAS 句柄，在所有者释放之前有效。
         */
        cublasHandle_t get() const noexcept { return handle_.get(); }

        /*!
         * @brief 组合现有 SpMV 视图和本对象持有的 BLAS 句柄。
         *
         * @details 只复制视图和句柄值。调用者负责配置一致的设备及流，并让源矩阵和资源所有者
         * 覆盖借用期。针对同一资源的视图副本共享可重绑描述符和工作区。
         *
         * @tparam T 矩阵与向量的实数精度。
         * @tparam I CSR 结构索引类型。
         * @param[in] sparse 已经准备的同设备 SpMV 借用视图。
         * @return 可交给 IterationOperations 的迭代视图。
         */
        template <linalg::Scalar T, CsrIndex I>
        IterationView<T, I> borrow(SparseView<T, I> sparse) const noexcept {
            return {sparse, get()};
        }

    private:
        LibraryResource<cublasHandle_t, cublasDestroy> handle_; //!< 持有库句柄并负责销毁。
    };

    /**
     * @class emberfield::execution::SparseHandle
     * @brief 在当前 CUDA 设备创建并持有 cuSPARSE 句柄。
     *
     * @details 内部 LibraryResource 记录设备并负责销毁。句柄可配合独立保存的矩阵、
     * 向量描述符和暂存空间使用。调用者按运算阶段管理这些资源，确保它们与句柄的设备及流相容。
     * 一次性稀疏运算可在调用作用域内持有句柄，重复 SpMV 可由资源所有者持有并逐次借出。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Core/Operators/Sparse/LibraryPhases.cuh。
     * // matrix、input、output 为已绑定的双精度描述符，alpha 和 beta 是主机标量。
     * SparseHandle sparse;
     * std::size_t bytes{};
     * const auto status = emberfield::operators::sparse::spmvSize(
     *     sparse.get(), CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matrix, input, &beta,
     *     output, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT, &bytes);
     * check(status, "cusparseSpMV_bufferSize");
     * // 后续可分配 bytes 字节的工作区，继续借用句柄执行 SpMV。
     * @endcode
     */
    class SparseHandle {
    public:
        /*!
         * @brief 在当前设备建立 cuSPARSE 句柄并交给内部所有者。
         * @throws CudaError 查询当前设备失败。
         * @throws std::runtime_error cuSPARSE 创建失败。
         */
        SparseHandle() { check(cusparseCreate(handle_.address()), "cusparseCreate"); }

        /*!
         * @brief 取得供 Core 稀疏原语借用的底层句柄。
         * @return 与当前资源关联的非拥有句柄，由所有者的生命周期限制。
         */
        cusparseHandle_t get() const noexcept { return handle_.get(); }

    private:
        LibraryResource<cusparseHandle_t, cusparseDestroy> handle_; //!< 持有库句柄并负责销毁。
    };

    /// 稀疏矩阵描述符的所有者。
    using SparseDescriptor = LibraryResource<cusparseSpMatDescr_t, cusparseDestroySpMat>;
    /// 稠密向量描述符的所有者。
    using VectorDescriptor = LibraryResource<cusparseDnVecDescr_t, cusparseDestroyDnVec>;
    /// 稠密矩阵描述符的所有者。
    using DenseDescriptor = LibraryResource<cusparseDnMatDescr_t, cusparseDestroyDnMat>;
    /// 传统稀疏矩阵描述符的所有者，供 GEAM2 等接口使用。
    using LegacyDescriptor = LibraryResource<cusparseMatDescr_t, cusparseDestroyMatDescr>;
    /// SpGEMM 各阶段共享的过程描述符所有者。
    using ProductDescriptor = LibraryResource<cusparseSpGEMMDescr_t, cusparseSpGEMM_destroyDescr>;

    /*!
     * @brief 取得给定实数精度对应的 CUDA 数值枚举。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @return float 对应 CUDA_R_32F，double 对应 CUDA_R_64F。
     */
    template <linalg::Scalar T>
    constexpr cudaDataType dataType() {
        return std::same_as<T, float> ? CUDA_R_32F : CUDA_R_64F;
    }

    /*!
     * @brief 用现有设备 CSR 数组建立零基 cuSPARSE 描述符。
     *
     * @details 根据 I 的宽度选择 32 位或 64 位索引，并用 T 选择 CUDA 数值类型。
     * 随后将矩阵行列数、存储项数以及三个数组地址绑定到描述符。
     * 输出所有者管理描述符，矩阵继续持有设备数组。数组地址或矩阵形状变化后，
     * 须在继续使用前重新建立匹配的描述符。
     *
     * @tparam T 矩阵系数的实数精度。
     * @tparam I CSR 行偏移与列索引类型。
     * @param[in,out] descriptor 当前设备上的空描述符槽，成功后拥有描述符。
     * @param[in] matrix 提供 CSR 结构、系数地址与尺寸的设备矩阵。
     * @pre 当前设备与矩阵及所有者一致。矩阵存储覆盖描述符使用期，释放前结束依赖操作。
     * @throws std::runtime_error cuSPARSE 创建描述符失败。
     */
    template <linalg::Scalar T, CsrIndex I>
    void createSparse(SparseDescriptor& descriptor, const CsrMatrix<T, I>& matrix) {
        constexpr auto indexType = sizeof(I) == 4 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
        check(cusparseCreateCsr(
                  descriptor.address(), matrix.rowCount(), matrix.columnCount(), matrix.nonZeroCount(),
                  const_cast<I*>(matrix.rowOffsets().deviceData()), const_cast<I*>(matrix.columnIndices().deviceData()),
                  const_cast<T*>(matrix.deviceValues()), indexType, indexType, CUSPARSE_INDEX_BASE_ZERO, dataType<T>()),
              "cusparseCreateCsr");
    }
} // namespace emberfield::execution
