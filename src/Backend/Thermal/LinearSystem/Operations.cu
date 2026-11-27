/**
 * @file src/Backend/Thermal/LinearSystem/Operations.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief GPU校验规范模式、组合后向Euler系数并从原始矩阵同步消元全部规定值。
 *
 * @details 形成稳态或后向欧拉候选系统，组合离散分量，并保留规定温度消元前后的矩阵关系。
 */
#include <Core/Algorithms/Thermal/BackwardEuler.cuh>
/**
 * @namespace emberfield::systems
 * @brief 构建带约束的稳态或瞬态线性系统。
 */

#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Backend/Thermal/LinearSystem/StepPlan.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <algorithm>
#include <cmath>
#include "../../../Core/DataStructure/Execution/DeviceChecks.cuh"
namespace emberfield::systems {
    namespace detail {
        /**
         * @class emberfield::systems::detail::SystemAccess
         * @brief 接管已通过检查的系统候选。
         * @code
         * auto s=SystemAccess::make(std::move(a),std::move(b));
         * @endcode
         */
        class SystemAccess {
        public:
            /*!
             * @brief 接管组合值。
             * @param[in] a 矩阵。
             * @param[in] b 右端。
             * @pre 全部验证成功。
             * @return 拥有系统。
             * @code
             * auto s=make(a,b);
             * @endcode
             */
            static LinearSystem make(Matrix a, Vector<double> b) { return LinearSystem(std::move(a), std::move(b)); }
        };
    } // namespace detail
    namespace {


        /*!
         * @brief 校验规范矩阵。


         * @param[in] a 输入。


         * @pre 无。


         * @note 无返回；非法输入invalid_argument。
         * @code
         * validate(a);
         * @endcode
         */
        void validate(const Matrix& a) {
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
        void validate(const Vector<double>& x, std::size_t n, int dev) {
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
    } // namespace
    void validateSystemValues(const Matrix& spatial, const Vector<double>& load) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::validateSystemValues", emberfield::NvtxColor::Cyan);
        validate(spatial);
        validate(load, spatial.rowCount(), spatial.rowOffsets().deviceId());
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
    LinearSystem buildSteadySystem(const Matrix& spatial, const Vector<double>& load) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::buildSteadySystem", emberfield::NvtxColor::Cyan);
        validate(spatial);
        validate(load, spatial.rowCount(), spatial.rowOffsets().deviceId());
        return detail::SystemAccess::make(spatial, load);
    }
    LinearSystem buildBackwardEulerSystem(const Matrix& spatial, const Matrix& capacity, const Vector<double>& load,
                                          const Vector<double>& previous, double dt) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::buildBackwardEulerSystem", emberfield::NvtxColor::Cyan);
        if (!std::isfinite(dt) || dt <= 0) {
            throw std::invalid_argument("实际时间步长必须正有限");
        }
        validate(spatial);
        validate(capacity);
        const auto n = spatial.rowCount(), nz = spatial.nonZeroCount();
        const int dev = spatial.rowOffsets().deviceId();
        device::require(capacity.values(), dev);
        if (capacity.rowCount() != n || capacity.nonZeroCount() != nz) {
            throw std::invalid_argument("空间和容量CSR模式不同");
        }
        validate(load, n, dev);
        validate(previous, n, dev);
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
        Matrix a = spatial, scaledMass = capacity;
        device::ErrorFlag status;
        operators::system::combine(nz, spatial.deviceValues(), scaledMass.deviceValues(), dt, a.deviceValues(),
                                   status.data());
        status.verify();
        linalg::IterationContext<double, assembly::Index> massOperation(scaledMass);
        Vector<double> rhs(n);
        massOperation.multiply(previous, rhs);
        operators::system::addLoad(n, load.deviceData(), rhs.deviceData(), status.data());
        status.verify();
        return detail::SystemAccess::make(std::move(a), std::move(rhs));
    }
    LinearSystem applyDirichlet(const LinearSystem& system, std::span<const std::uint64_t> dofs,
                                std::span<const double> values) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::systems::applyDirichlet", emberfield::NvtxColor::Cyan);
        const auto& old = system.matrix();
        const auto n = old.rowCount();
        device::require(old.values(), old.rowOffsets().deviceId());
        if (dofs.size() != values.size()) {
            throw std::invalid_argument("规定值数组长度不匹配");
        }
        std::vector<unsigned char> mask(n, 0);
        std::vector<double> g(n, 0);
        for (std::size_t i = 0; i < dofs.size(); ++i) {
            if (dofs[i] >= n || (i && dofs[i] <= dofs[i - 1]) || !std::isfinite(values[i])) {
                throw std::invalid_argument("规定值编号必须有序唯一且数值有限");
            }
            mask[dofs[i]] = 1;
            g[dofs[i]] = values[i];
        }
        CudaBuffer<unsigned char> maskDevice{std::span<const unsigned char>(mask)};
        CudaBuffer<double> prescribed{std::span<const double>(g)};
        Matrix a = old;
        Vector<double> rhs(n);
        device::ErrorFlag flag;
        operators::system::eliminate(n, old.rowOffsets().deviceData(), old.columnIndices().deviceData(),
                                     old.deviceValues(), system.rhs().deviceData(), maskDevice.deviceData(),
                                     prescribed.deviceData(), a.deviceValues(), rhs.deviceData(), flag.data());
        flag.verify();
        return detail::SystemAccess::make(std::move(a), std::move(rhs));
    }

    namespace detail {
        /**
         * @brief 固定系统资源与独占右端暂存。
         * @code
         * Impl p(s,m,dt,dofs);
         * @endcode
         */
        struct BackwardEulerPlan::Impl {
            Matrix original_, //!< 消元前的系统矩阵。
                eliminated_; //!< 应用规定温度条件后的矩阵。
            std::unique_ptr<linalg::IterationContext<double, assembly::Index>> mass_; //!< 拥有M/dt快照和乘法资源。
            std::vector<std::uint64_t> dofs_; //!< 固定有序约束集合。
            CudaBuffer<unsigned char> mask_; //!< 固定约束掩码。
            CudaBuffer<double> prescribed_; //!< 当前稠密g暂存。
            /*!
             * @brief 创建固定矩阵和资源。
             * @param[in] spatial S。
             * @param[in] capacity M。
             * @param[in] dt 步长。
             * @param[in] dofs 固定约束集合。
             * @pre 同原后向Euler前提。
             * @note 无。
             * @code
             * Impl p(s,m,dt,dofs);
             * @endcode
             */
            Impl(const Matrix& spatial, const Matrix& capacity, double dt, std::span<const std::uint64_t> dofs) :
                dofs_(dofs.begin(), dofs.end()) {
                if (!std::isfinite(dt) || dt <= 0) {
                    throw std::invalid_argument("后向Euler步长必须为正有限值");
                }
                validate(spatial);
                validate(capacity);
                const auto n = spatial.rowCount(), nz = spatial.nonZeroCount();
                const int dev = spatial.rowOffsets().deviceId();
                device::require(capacity.values(), dev);
                if (capacity.rowCount() != n || capacity.nonZeroCount() != nz) {
                    throw std::invalid_argument("空间和容量CSR模式不同");
                }
                device::ErrorFlag pattern;
                operators::system::equalPattern(n + 1, spatial.rowOffsets().deviceData(),
                                                capacity.rowOffsets().deviceData(), pattern.data());
                operators::system::equalPattern(nz, spatial.columnIndices().deviceData(),
                                                capacity.columnIndices().deviceData(), pattern.data());
                try {
                    pattern.verify();
                }
                catch (const std::overflow_error&) {
                    throw std::invalid_argument("空间和容量CSR模式不同");
                }
                Matrix a = spatial, scaledMass = capacity;
                device::ErrorFlag status;
                operators::system::combine(nz, spatial.deviceValues(), scaledMass.deviceValues(), dt, a.deviceValues(),
                                           status.data());
                status.verify();

                mass_ = std::make_unique<linalg::IterationContext<double, assembly::Index>>(scaledMass);
                original_ = std::move(a);
                Vector<double> zero(n);
                device::check(cudaMemset(zero.deviceData(), 0, n * sizeof(double)));
                std::vector<double> g(dofs.size(), 0);
                auto constrained = applyDirichlet(SystemAccess::make(original_, std::move(zero)), dofs, g);
                eliminated_ = constrained.matrix();
                std::vector<unsigned char> mask(n, 0);
                for (auto id : dofs) {
                    mask[id] = 1; // applyDirichlet已核查集合。
                }
                mask_ = CudaBuffer<unsigned char>(mask);
                prescribed_ = CudaBuffer<double>(n);
            }
        };
        BackwardEulerPlan::BackwardEulerPlan(const Matrix& spatial, const Matrix& capacity, double dt,
                                             std::span<const std::uint64_t> dofs) :
            impl_(std::make_unique<Impl>(spatial, capacity, dt, dofs)) {}
        BackwardEulerPlan::~BackwardEulerPlan() noexcept = default;
        LinearSystem BackwardEulerPlan::build(const Vector<double>& load, const Vector<double>& previous,
                                              std::span<const double> prescribed) {
            EMBERFIELD_NVTX_SCOPE("emberfield::systems::detail::BackwardEulerPlan::build");
            auto& s = *impl_;
            const auto n = s.original_.rowCount();
            const auto dev = s.original_.rowOffsets().deviceId();
            validate(load, n, dev);
            validate(previous, n, dev);
            if (prescribed.size() != s.dofs_.size()) {
                throw std::invalid_argument("规定值数组长度不匹配");
            }
            std::vector<double> g(n, 0);
            for (std::size_t i = 0; i < prescribed.size(); ++i) {
                if (!std::isfinite(prescribed[i])) {
                    throw std::invalid_argument("规定值必须有限");
                }
                g[s.dofs_[i]] = prescribed[i];
            }
            s.prescribed_.copyFromHost(g);
            Vector<double> history(n), rhs(n);
            device::ErrorFlag status;
            auto verify = [&] { status.verify(); };
            auto massOperation = s.mass_->operations();
            algorithms::thermal::backwardEulerRhs(s.original_, massOperation, load, previous, s.mask_.deviceData(),
                                                  s.prescribed_.deviceData(), history, rhs, status.data(), verify);
            return SystemAccess::make(s.eliminated_, std::move(rhs));
        }
    } // namespace detail
} // namespace emberfield::systems
