/**
 * @file include/Core/DataStructure/Execution/DeviceScope.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 临时设备选择的资源基础类型。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#pragma once
#include <Core/DataStructure/Storage/Memory.cuh>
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
} // namespace emberfield::linalg::detail
