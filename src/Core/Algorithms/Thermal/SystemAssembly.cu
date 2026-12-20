#include <Core/Algorithms/Thermal/SystemAssembly.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <cmath>

namespace emberfield::algorithms::thermal {
    void requireMatchingPatterns(const SystemMatrix& spatial, const SystemMatrix& capacity) {
        const auto n = spatial.rowCount(), nz = spatial.nonZeroCount();
        if (capacity.rowCount() != n || capacity.nonZeroCount() != nz) {
            throw std::invalid_argument("空间和容量CSR模式不同");
        }
        device::ErrorFlag pattern;
        operators::system::equalPattern(n + 1, spatial.rowOffsets().deviceData(), capacity.rowOffsets().deviceData(),
                                        pattern.data());
        operators::system::equalPattern(nz, spatial.columnIndices().deviceData(), capacity.columnIndices().deviceData(),
                                        pattern.data());
        try {
            pattern.verify();
        }
        catch (const std::overflow_error&) {
            throw std::invalid_argument("空间和容量CSR模式不同");
        }
    }

    void assembleBackwardEulerMatrix(const SystemMatrix& spatial, double dt, SystemMatrix& scaledMass,
                                     SystemMatrix& output) {
        device::ErrorFlag status;
        operators::system::combine(spatial.nonZeroCount(), spatial.deviceValues(), scaledMass.deviceValues(), dt,
                                   output.deviceValues(), status.data());
        status.verify();
    }

    void eliminateDirichlet(const SystemMatrix& original, const Vector<double>& rhs, const unsigned char* mask,
                            const double* prescribed, SystemMatrix& matrix, Vector<double>& output) {
        device::ErrorFlag status;
        operators::system::eliminate(original.rowCount(), original.rowOffsets().deviceData(),
                                     original.columnIndices().deviceData(), original.deviceValues(), rhs.deviceData(),
                                     mask, prescribed, matrix.deviceValues(), output.deviceData(), status.data());
        status.verify();
    }

    /*!
     * @brief 校验规范矩阵。


     * @param[in] a 输入。


     * @pre 无。


     * @note 无返回；非法输入invalid_argument。
     * @code
     * validate(a);
     * @endcode
     */
    void validateSystemInput(const SystemMatrix& a) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::validate", emberfield::NvtxColor::Cyan);
        if (!a.rowCount() || a.rowCount() != a.columnCount()) {
            throw std::invalid_argument("系统需要非空方阵");
        }
        const int dev = a.rowOffsets().deviceId();
        device::require(a.rowOffsets(), dev);
        device::require(a.columnIndices(), dev);
        device::require(a.values(), dev);
        device::ErrorFlag flag;
        operators::system::canonical(a.rowCount(), a.rowOffsets().deviceData(), a.columnIndices().deviceData(),
                                     a.deviceValues(), flag.data());
        try {
            flag.verify();
        }
        catch (const std::overflow_error&) {
            throw std::invalid_argument("系统CSR必须规范、含全对角且数值有限");
        }
    }

    /*!
     * @brief 校验向量形状、设备与有限性。
     * @param[in] x 向量。
     * @param[in] n 维度。
     * @param[in] dev 设备。
     * @pre 无。
     * @note 无返回；非法输入invalid_argument。
     * @code
     * validate(x,n,dev);
     * @endcode
     */
    void validateSystemInput(const Vector<double>& x, std::size_t n, int dev) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::validate", emberfield::NvtxColor::Cyan);
        if (x.size() != n) {
            throw std::invalid_argument("系统向量维度不匹配");
        }
        device::require(x.values(), dev);
        device::ErrorFlag flag;
        operators::system::finiteVector(n, x.deviceData(), flag.data());
        try {
            flag.verify();
        }
        catch (const std::overflow_error&) {
            throw std::invalid_argument("系统向量非有限");
        }
    }

    void validateTemperatureState(const Vector<double>& x, std::span<const std::uint64_t> dofs,
                                  std::span<const double> values) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::validateTemperatureState", emberfield::NvtxColor::Cyan);
        if (!x.size() || dofs.size() != values.size()) {
            throw std::invalid_argument("温度场或约束数组错误");
        }
        device::require(x.values(), x.deviceId());
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            if (dofs[i] >= x.size() || (i && dofs[i] <= dofs[i - 1]) || !std::isfinite(values[i]) || values[i] < 0) {
                throw std::invalid_argument("温度约束无效");
            }
        }
        CudaBuffer<std::uint64_t> ids(dofs);
        CudaBuffer<double> g(values);
        device::ErrorFlag flag;
        operators::system::temperature(x.size(), x.deviceData(), dofs.size(), ids.deviceData(), g.deviceData(),
                                       flag.data());
        try {
            flag.verify();
        }
        catch (const std::overflow_error&) {
            throw std::invalid_argument("历史温度必须有限非负并满足规定值");
        }
    }

    Vector<double> projectTemperatureState(const Vector<double>& x, std::span<const std::uint64_t> dofs,
                                           std::span<const double> values) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::projectTemperatureState", emberfield::NvtxColor::Cyan);
        validateTemperatureState(x, {}, {});
        if (dofs.size() != values.size()) {
            throw std::invalid_argument("温度约束数组错误");
        }
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            if (dofs[i] >= x.size() || (i && dofs[i] <= dofs[i - 1]) || !std::isfinite(values[i]) || values[i] < 0) {
                throw std::invalid_argument("温度约束无效");
            }
        }
        Vector<double> result = x;
        if (!dofs.empty()) {
            CudaBuffer<std::uint64_t> ids(dofs);
            CudaBuffer<double> g(values);
            operators::system::project(dofs.size(), ids.deviceData(), g.deviceData(), result.deviceData());
            device::check(cudaGetLastError());
            device::check(cudaStreamSynchronize(nullptr));
        }
        return result;
    }
} // namespace emberfield::algorithms::thermal
