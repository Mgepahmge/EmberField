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
     * @brief 激活设备并在析构时尽力恢复原设备，禁止复制。
     * @code
     * OperationScope scope(vector.deviceId());
     * @endcode
     */
    class OperationScope {
    public:
        /*!
         * @brief 保存并切换设备。
         * @param[in] device 设备编号，负数表示不切换。
         * @pre 非负编号必须有效。
         * @note 无；CUDA错误抛CudaError。
         * @code
         * OperationScope scope(0);
         * @endcode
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
         * @brief 尽力恢复设备，无参数、无额外约束、无返回值。
         * @code
         * { OperationScope scope(0); }
         * @endcode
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
     * @brief 检查操作数设备是否一致。
     * @param[in] devices 设备编号，忽略 -1。
     * @pre 无额外约束，不一致时抛异常。
     * @return 公共设备或 -1。
     * @code
     * auto device = commonDevice({x.deviceId(), y.deviceId()});
     * @endcode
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
