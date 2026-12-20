/**
 * @file include/Core/DataStructure/Execution/DeviceScope.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供作用域内的 CUDA 设备选择及同设备检查。
 *
 * @details 作用域保存并在退出时恢复线程原设备。共用设备查询忽略未绑定的设备号并拒绝冲突，供操作准备选择调用环境。
 */
#pragma once
#include <Core/DataStructure/Storage/Memory.cuh>
#include <initializer_list>

namespace emberfield::linalg::detail {
    /**
     * @class emberfield::linalg::detail::OperationScope
     * @brief 在当前线程的词法作用域内选择 CUDA 设备。
     *
     * @details 非负设备编号使构造函数先保存线程原设备，再选择目标设备。
     * 负编号直接构造空作用域。正常退出或异常展开时，析构尽力恢复记录的设备，
     * 因此嵌套作用域依次恢复各自记录的进入设备。作用域在进入它的线程上使用，
     * 并由该线程负责退出。流上的提交、等待和缓冲区寿命由具体运算管理。
     *
     * @par 使用示例
     * @code{.cpp}
     * const int device = commonDevice({x.deviceId(), y.deviceId()});
     * {
     *     OperationScope scope(device);
     *     // 这里提交需要当前设备与向量归属一致的运算。
     * }
     * // 作用域退出时尝试恢复原设备。
     * @endcode
     */
    class OperationScope {
    public:
        /*!
         * @brief 保存调用线程的 CUDA 设备并选择目标设备。
         * @param[in] device 目标设备编号，负值跳过设备查询和切换。
         * @throws CudaError 查询原设备或设置目标设备失败。
         */
        explicit OperationScope(int device) {
            if (device >= 0) {
                auto code = cudaGetDevice(&previousDevice_);
                if (code != cudaSuccess) {
                    throw CudaError(code, "cudaGetDevice");
                }
                code = cudaSetDevice(device);
                if (code != cudaSuccess) {
                    throw CudaError(code, "cudaSetDevice");
                }
            }
        }

        /*!
         * @brief 在析构线程上尝试恢复构造时记录的设备。
         *
         * @details 记录值非负时调用 cudaSetDevice，返回状态由析构函数忽略。
         */
        ~OperationScope() noexcept {
            if (previousDevice_ >= 0) {
                (void)cudaSetDevice(previousDevice_);
            }
        }

        OperationScope(const OperationScope&) = delete; //!< 禁止复制设备状态。
        OperationScope& operator=(const OperationScope&) = delete; //!< 禁止覆盖设备状态。
    private:
        int previousDevice_{-1}; //!< 原设备；负数表示未切换。
    };

    /*!
     * @brief 从多个归属编号中确定唯一的有效设备。
     *
     * @details 忽略所有负值。遇到第一个非负值时记录该设备，
     * 随后每个非负值须与之相同。全为空归属时返回 -1，可直接交给 OperationScope。
     *
     * @param[in] devices 操作数的设备编号序列，负值表示未绑定。
     * @return 公共设备编号，所有编号均为负或序列为空时为 -1。
     * @throws std::invalid_argument 两个非负设备编号不同。
     */
    inline int commonDevice(std::initializer_list<int> devices) {
        int result = -1;
        for (const int device : devices) {
            if (device >= 0) {
                if (result >= 0 && result != device) {
                    throw std::invalid_argument("Operands belong to different CUDA devices");
                }
                result = device;
            }
        }
        return result;
    }
} // namespace emberfield::linalg::detail
