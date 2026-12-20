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

namespace emberfield::device {
    /*!
     * @brief 将组装或线性系统路径的 CUDA 失败状态转为异常。
     * @param[in] status CUDA 运行时调用返回的状态。
     * @throws CudaError 状态不是 cudaSuccess。
     */
    inline void check(cudaError_t status) {
        if (status != cudaSuccess) {
            throw CudaError(status, "组装或线性系统CUDA操作");
        }
    }

    /*!
     * @brief 校验当前设备及 Global 缓冲区的归属。
     *
     * @details 先查询线程当前 CUDA 设备，再检查当前设备等于 expected、缓冲区采用 Global 策略。
     * 非空缓冲还必须记录相同的所属设备。空缓冲仍检查策略及当前设备。
     *
     * @tparam T 满足 BufferElement 的元素类型。
     * @param[in] b 待核对的缓冲区。
     * @param[in] expected 本次操作要求的 CUDA 设备编号。
     * @throws CudaError 查询当前设备失败。
     * @throws std::invalid_argument 存储策略或设备归属不满足约定。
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
     * @brief 持有一个可供设备算子累计失败状态的整数。
     *
     * @details 构造在当前设备分配并清零一个整数。设备算子通过 data() 借用地址，
     * 在检测到无效数值或结构时写入非零状态。一个候选流程的多个默认流操作可共享此标志，
     * 让一次回读覆盖整个流程。
     *
     * @par 检查与提交
     * verify() 先检查最近的 CUDA 启动错误，再将整数复制到主机。非零值统一报告为
     * std::overflow_error，调用方可按具体操作解释失败。候选缓冲区的发布由调用方决定。
     * 检查保留原状态。独立候选可使用新对象，借用的设备操作须在标志释放前结束。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Core/Operators/Sparse/System.cuh。a 和 b 指向当前设备的同长索引数组。
     * ErrorFlag pattern;
     * emberfield::operators::system::equalPattern(count, a, b, pattern.data());
     * pattern.verify();
     * // 正常返回后可继续使用逐槽对齐的结构。
     * @endcode
     */
    class ErrorFlag {
    public:
        /*!
         * @brief 在当前设备分配并提交单个状态字的清零。
         * @throws CudaError 设备分配或清零调用失败。
         */
        ErrorFlag() : value_(1) { check(cudaMemset(value_.deviceData(), 0, sizeof(int))); }

        /*!
         * @brief 借用供设备操作更新的状态字地址。
         * @return 指向本对象持有的一个设备整数。使用期受本对象及其存储的生命周期约束。
         */
        int* data() { return value_.deviceData(); }

        /*!
         * @brief 检查 CUDA 启动状态并同步回读设备标志。
         *
         * @details 先读取最近的 CUDA 错误，再复制状态字到主机。正常返回表示回读值为零。
         * 默认流上的前序操作可通过这次回读完成。使用其他流写入时，调用者须先建立完成依赖。
         *
         * @throws CudaError 启动检查、设备作用域切换或状态回读失败。
         * @throws std::overflow_error 设备状态字非零。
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
     * @brief 计算每块 128 线程的有界启动网格。
     * @param[in] n 正的逻辑工作量。
     * @pre n 大于零。规模超过网格容量时，设备核须按网格步长覆盖剩余项。
     * @return 向上取整得到的块数，上限为 65535。
     */
    inline unsigned grid(std::size_t n) {
        return static_cast<unsigned>(std::min<std::size_t>((n - 1) / 128 + 1, 65535));
    }
} // namespace emberfield::device
