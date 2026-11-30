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
     *
     * @code{.cpp}
     * check(cudaGetDevice(&device), "cudaGetDevice");
     * @endcode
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
     *
     * @code{.cpp}
     * check(cublasCreate(&handle), "cublasCreate");
     * @endcode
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
     *
     * @code{.cpp}
     * check(cusparseCreate(&handle), "cusparseCreate");
     * @endcode
     */
    inline void check(cusparseStatus_t status, const char* operation) {
        if (status != CUSPARSE_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(operation) + ": " + cusparseGetErrorString(status));
        }
    }

    /**
     * @class emberfield::execution::LibraryResource
     * @brief 独占与 CUDA 设备关联的库句柄或描述符。
     *
     * @details
     * 默认构造记录当前设备，等待库的创建调用通过 address() 填入句柄。外层具体资源类型负责调用对应 create
     * 并核对状态；若后续配置失败， 已获得的句柄仍由成员析构接管。
     *
     * 析构在原创建设备上尽力销毁对象，再由设备作用域恢复进入析构时的设备。没有句柄时无需销毁。禁止复制，借用方必须等设备操作完成后再让资源退出其使用周期。
     *
     * @tparam T 由模板声明约束的 T 类型。
     * @tparam Destroy 与资源句柄类型匹配的 CUDA 库销毁函数。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * LibraryResource<cusparseMatDescr_t, cusparseDestroyMatDescr> resource;
     * check(cusparseCreateMatDescr(resource.address()), "cusparseCreateMatDescr");
     * const auto descriptor = resource.get();
     * @endcode
     */
    template <class T, auto Destroy>
        requires std::is_pointer_v<T> && std::invocable<decltype(Destroy), T>
    class LibraryResource {
    public:
        /*!
         * @brief 记录当前设备并建立尚未绑定句柄的资源槽。
         *
         * @details
         * 构造查询线程当前 CUDA 设备，为后续创建调用和析构释放记录位置。句柄初始为空；初始化后将 address() 传给与 T 和
         * Destroy 匹配的库创建函数。
         *
         * 库创建失败后仍可以让该所有者正常析构。调用者不应将已含有效句柄的槽再次传给创建函数。
         * @throws CudaError 无法查询当前设备。
         */
        LibraryResource() { check(cudaGetDevice(&device_), "cudaGetDevice"); }
        LibraryResource(const LibraryResource&) = delete;
        LibraryResource& operator=(const LibraryResource&) = delete;

        /*!
         * @brief 在资源创建设备上尝试销毁句柄或描述符。
         *
         * @details
         * 资源已绑定时进入其设备作用域并调用模板指定的销毁函数。恢复线程切入前设备由作用域析构完成。未绑定资源无需发出销毁请求。
         *
         * 析构为 noexcept，设备选择或释放失败不向调用者传播。外部异步任务必须在资源进入析构前停止使用句柄。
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
         * @brief 取得供库创建函数一次性填入的句柄槽。
         * @pre 该槽必须为空，且只交给与资源类型对应的库创建调用。
         * @return 指向所有者内的句柄槽，所有者生命周期覆盖本次创建调用。
         */
        T* address() noexcept { return &value_; }
        /*!
         * @brief 借用当前存放的库句柄或描述符。
         * @return 底层指针；尚未创建时为空。返回值不携带所有权，其有效期由本资源覆盖。
         */
        T get() const noexcept { return value_; }

    private:
        T value_{};
        int device_{};
    };

    /**
     * @class emberfield::execution::BlasHandle
     * @brief 创建并持有一个与当前设备绑定的 cuBLAS 句柄。
     *
     * @details
     * 构造先调用 cuBLAS 创建，随后按选项设置 pedantic
     * 计算模式。设置失败时成员资源自动销毁已创建的句柄。资源随持有对象析构， 在创建设备上释放并恢复原线程设备。
     *
     * 调用者可以在多个同设备计算步骤顺序复用句柄，借用迭代视图时应让 SparseView 的原所有者和本对象同时存活。cuBLAS
     * 原始句柄只在 Core 运算侧使用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * BlasHandle blas(true);
     * auto iteration = blas.borrow(spmvResources.view());
     * @endcode
     */
    class BlasHandle {
    public:
        /*!
         * @brief 在当前设备创建并配置 cuBLAS 句柄。
         *
         * @details
         * 先把句柄写入设备绑定的 RAII 所有者，再根据配置设置 cuBLAS 的运算模式。若设置失败，构造展开会释放已分配句柄。
         *
         * 为迭代上下文创建时可启用 pedantic 模式；创建后，本类不负责决定输入输出或配置其他执行状态。
         * @param[in] pedantic 为 true 时选择 CUBLAS_PEDANTIC_MATH。
         * @throws CudaError CUDA 设备查询失败。
         * @throws std::runtime_error cuBLAS 创建或配置失败。
         *
         * @code{.cpp}
         * BlasHandle blas(true);
         * @endcode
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
         * @brief 将给定稀疏资源与本 BLAS 句柄组合为迭代视图。
         *
         * @details
         * 创建过程只复制执行视图和库指针，复用原 SpMV 描述符及 BLAS 上下文。这一步不分配向量、工作区或新的句柄。
         *
         * 算法使用视图期间，原 SpMV 资源和 cuBLAS 所有者都应保持有效。同一可写描述符不能被多个调用并发重绑。
         *
         * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
         * @tparam I 有符号 CSR 行偏移和列索引类型，满足 CsrIndex。
         * @param[in] sparse 与当前 BLAS 资源绑定同一执行设备的稀疏资源借用。
         * @pre 调用方保证两类资源由同一设备使用，并按视图契约串行访问。
         * @return 只用于访问 Core 迭代原语的非拥有视图。
         *
         * @code{.cpp}
         * auto view = blas.borrow(spmvResources.view());
         * @endcode
         */
        template <linalg::Scalar T, CsrIndex I>
        IterationView<T, I> borrow(SparseView<T, I> sparse) const noexcept {
            return {sparse, get()};
        }

    private:
        LibraryResource<cublasHandle_t, cublasDestroy> handle_;
    };

    /**
     * @class emberfield::execution::SparseHandle
     * @brief 创建并拥有独立的 cuSPARSE 上下文。
     *
     * @details
     * 构造将当前设备及成功创建的句柄交给 RAII
     * 成员。矩阵或向量描述符可以与这一句柄配合使用，但它们由各自独立的所有者管理。
     *
     * 持有者负责使调用在所属设备上进行，并让需要该上下文的操作先完成，再退出资源作用域。析构在创建设备上尽力销毁，只读借用不能改变对象寿命。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * SparseHandle sparse;
     * const auto handle = sparse.get();
     * @endcode
     */
    class SparseHandle {
    public:
        /*!
         * @brief 在当前 CUDA 设备创建 cuSPARSE 资源。
         *
         * @details
         * 当前设备先由成员所有者记录，随后将新句柄写入该资源槽并检查返回状态。若库返回错误，构造中已得到的非空资源由成员的析构负责清理。
         *
         * 调用者可为重复 SpMV 持有同一实例，也可在一次性稀疏加法或转置中使用调用内临时实例。
         * @throws CudaError 无法取得当前设备。
         * @throws std::runtime_error cuSPARSE 创建失败。
         */
        SparseHandle() { check(cusparseCreate(handle_.address()), "cusparseCreate"); }
        /*!
         * @brief 取得供 Core 稀疏原语借用的底层句柄。
         * @return 与当前资源关联的非拥有句柄，由所有者的生命周期限制。
         */
        cusparseHandle_t get() const noexcept { return handle_.get(); }

    private:
        LibraryResource<cusparseHandle_t, cusparseDestroy> handle_;
    };

    using SparseDescriptor = LibraryResource<cusparseSpMatDescr_t, cusparseDestroySpMat>;
    using VectorDescriptor = LibraryResource<cusparseDnVecDescr_t, cusparseDestroyDnVec>;
    using DenseDescriptor = LibraryResource<cusparseDnMatDescr_t, cusparseDestroyDnMat>;
    using LegacyDescriptor = LibraryResource<cusparseMatDescr_t, cusparseDestroyMatDescr>;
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
     * @brief 用已有设备 CSR 数组建立 cuSPARSE 描述符。
     *
     * @details
     * 按结构索引宽度和数值精度选择 CUDA 库的索引和标量表示，然后绑定尺寸及底层行偏移、列索引和系数地址。此操作不复制
     * CSR 数组， 不转移这些缓冲的所有权。
     *
     * 描述符活跃期间矩阵对象须保持其存储地址稳定。调用方应在释放矩阵缓冲前释放描述符，并按对应运算要求完成挂起操作。
     *
     * @tparam T 实数标量类型，满足 linalg::Scalar 约束。
     * @tparam I 有符号 CSR 行偏移和列索引类型，满足 CsrIndex。
     * @param[in,out] descriptor 由调用者持有的空稀疏描述符所有者。
     * @param[in] matrix 设备上的 CSR，提供可借用地址及尺寸。
     * @pre 矩阵及描述符属于当前设备，descriptor 未绑定其他句柄。
     * @note 本函数无返回值。
     * @throws std::runtime_error cuSPARSE 拒绝描述符创建。
     *
     * @code{.cpp}
     * createSparse(descriptor, matrix);
     * @endcode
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
