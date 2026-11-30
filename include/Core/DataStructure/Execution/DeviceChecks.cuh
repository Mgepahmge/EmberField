/**
 * @file include/Core/DataStructure/Execution/DeviceChecks.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 检查 CUDA 设备缓冲和设备侧错误标志。
 *
 * @details 工具将 CUDA 状态转为可定位的异常，验证缓冲区所属设备及策略，并支持把设备数值失败标志同步作为宿主错误报告。
 */
/**
 * @namespace emberfield::device
 * @brief 提供内部CUDA错误和设备契约辅助。
 */

#pragma once
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <algorithm>
#include <array>
#include <stdexcept>

/**
 * @brief 提供内部CUDA错误和设备契约辅助。
 */
namespace emberfield::device {
    /*!
     * @brief 检查CUDA调用。
     * @param[in] status 返回码。
     * @pre 无。
     * @note 无返回，失败CudaError。
     * @code
     * check(cudaGetLastError());
     * @endcode
     */
    inline void check(cudaError_t status) {
        if (status != cudaSuccess) {
            throw CudaError(status, "组装或线性系统CUDA操作");
        }
    }
    /*!
     * @brief 验证global缓冲区设备。
     * @tparam T 缓冲元素。
     * @param[in] b 输入。
     * @param[in] expected 预期设备。
     * @pre 无。
     * @note 无返回，策略或设备错误invalid_argument。
     * @code
     * require(b,device);
     * @endcode
     */
    template <BufferElement T>
    void require(const CudaBuffer<T>& b, int expected) {
        int current = -1;
        check(cudaGetDevice(&current));
        if (b.memoryType() != MemoryType::Global || current != expected || (!b.empty() && b.deviceId() != expected)) {
            throw std::invalid_argument("操作要求当前设备上的global缓冲区");
        }
    }
    /**
     * @class emberfield::device::ErrorFlag
     * @brief 同步检查候选运算状态；状态非零时拒绝发布。
     * @code
     * ErrorFlag status; kernel<<<1,1>>>(status.data()); status.verify();
     * @endcode
     */
    class ErrorFlag {
    public:
        /*!
         * @brief 创建零状态；无参数无前提。
         * @note 无返回。
         * @code
         * ErrorFlag f;
         * @endcode
         */
        ErrorFlag() : value_(1) { check(cudaMemset(value_.deviceData(), 0, sizeof(int))); }
        /*!
         * @brief 获取设备状态地址；无参数无前提。
         * @return 借用指针。
         * @code
         * auto p=f.data();
         * @endcode
         */
        int* data() { return value_.deviceData(); }
        /*!
         * @brief 检查启动与数值状态；无参数无前提。
         *
         * @details 先读取最近的 CUDA
         * 启动错误，再将设备上的单个状态字同步复制到主机。设备状态为非零时将本次候选报告为数值失败。
         *
         * 状态地址由 ErrorFlag
         * 持有，默认流上依次提交的检查算子可以使用同一地址。该入口不会清零状态字，处理下一次独立候选时应使用已初始化的状态。
         *
         * @throws CudaError CUDA 启动或回读失败。
         * @throws std::overflow_error 一个或多个设备工作项报告了不可表示的数值。
         *
         * @note 无返回，数值失败overflow_error。
         * @code
         * f.verify();
         * @endcode
         */
        void verify() const {
            check(cudaGetLastError());
            std::array<int, 1> host{};
            value_.copyToHost(host);
            if (host[0]) {
                throw std::overflow_error("组装或线性系统出现不可表示的浮点结果");
            }
        }

    private:
        CudaBuffer<int> value_; //!< 拥有单个设备错误标志。
    };
    /*!
     * @brief 计算有界网格。
     * @param[in] n 非零工作量。
     * @pre n>0。
     * @return 128线程块数。
     * @code
     * kernel<<<grid(n),128>>>(...);
     * @endcode
     */
    inline unsigned grid(std::size_t n) {
        return static_cast<unsigned>(std::min<std::size_t>((n - 1) / 128 + 1, 65535));
    }
} // namespace emberfield::device
