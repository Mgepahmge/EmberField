/**
 * @file include/Backend/Thermal/PostprocessOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 独立的P1场重建、Fourier热流及积分归约GPU运算。
 *
 * @details 向算例层提供热传导计算接口及运行状态。
 */
#pragma once
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>
namespace emberfield::thermal {


    /*!
     * @brief 同时计算批内P1梯度和积分。


     * @param[in] cells 有效单元数据。


     * @param[in] temperature 同设备global状态。
     * @pre 当前设备与输入一致，无并发修改。


     * @return 同序拥有的主机结果。
     * @throws std::invalid_argument 非法形状；CudaError设备失败；overflow_error非有限结果。
     * @code
     * auto v=evaluateP1Gradient(cells,t);
     * @endcode
     */
    std::vector<P1CellValue> evaluateP1Gradient(std::span<const P1CellSample> cells, const Vector<double>& temperature);
    /*!
     * @brief GPU计算q=-k gradT。
     * @param[in] gradients 三分量扁平梯度。
     * @param[in] conductivity 每单元正系数。
     * @pre 同序有限。
     * @return 同序三分量热流，非有限抛overflow_error。
     * @code
     * auto q=applyFourierLaw(g,k);
     * @endcode
     */
    std::vector<std::array<double, 3>> applyFourierLaw(std::span<const std::array<double, 3>> gradients,
                                                       std::span<const double> conductivity);

    /*!
     * @brief GPU侧面功率积分的线性求值。

     * @param[in] samples 一批预积分项。

     * @param[in] temperature 温度。
     * @pre 样本合法、当前设备一致。

     * @return 逐侧向外功率；非法invalid_argument。
     * @code
     * auto p=integrateBoundaryPowerBatch(s,t);
     * @endcode
     */
    std::vector<double> integrateBoundaryPowerBatch(std::span<const BoundaryPowerSample> samples,
                                                    const Vector<double>& temperature);
    /*!
     * @brief GPU求和和选择DOF归约。
     * @param[in] values 设备数值。
     * @param[in] selected 空时归约所有，否则只归约指定索引。
     * @pre 当前设备一致、索引有效。
     * @return 有限总和；数值失败overflow_error。
     * @code
     * auto total=sumValues(v);
     * @endcode
     */
    double sumValues(const Vector<double>& values, std::span<const std::uint64_t> selected = {});

    /*!
     * @brief GPU归约一批区域单元。

     * @param[in] values 同序重建值。

     * @param[in] volumes 正单元体积。
     * @pre 非空等长有限数组。

     * @return 五个标量；非法invalid_argument，非有限overflow_error。
     * @code
     * auto s=reduceRegion(v,volume);
     * @endcode
     */
    RegionStatistics reduceRegion(std::span<const P1CellValue> values, std::span<const double> volumes);

    /*!
     * @brief GPU gather及加权插值，只回读传感器标量。

     * @param[in] samples 已定位样本。
     * @param[in] temperature 当前全DOF温度。

     * @pre global同设备。

     * @return 同序温度。
     * @throws std::invalid_argument 非法索引/权重；数值/CUDA异常传播。
     * @code
     * auto v=interpolateTemperature(s,t);
     * @endcode
     */
    std::vector<double> interpolateTemperature(std::span<const TemperatureSample> samples,
                                               const Vector<double>& temperature);
} // namespace emberfield::thermal

/**
 * @brief 后处理专用的有界设备执行组件，不改变独立主机适配接口。
 */
namespace emberfield::thermal::detail {
    /**
     * @class emberfield::thermal::detail::P1PostprocessWorkspace
     * @brief 固定P1样本可选常驻，批中间场留在设备；不可并发。
     * @details 借用samples至析构，调用方禁止修改/搬移；最多缓存cacheBytes，超限显式流式。
     * @code
     * P1PostprocessWorkspace work(samples,4096,256*1024*1024);
     * @endcode
     */
    class P1PostprocessWorkspace {
    public:
        /*!
         * @brief 建立批工作区。
         * @param[in] samples 静态样本借用。
         * @param[in] batchCapacity 最大批。
         * @param[in] cacheBytes 可选静态缓存字节上限，0禁用。
         * @pre 样本生命周期覆盖本对象。
         * @note 无，非法参数invalid_argument，CUDA错误传播。
         * @code
         * P1PostprocessWorkspace work(samples,4096,0);
         * @endcode
         */
        P1PostprocessWorkspace(std::span<const P1CellSample> samples, std::size_t batchCapacity,
                               std::size_t cacheBytes);
        /*!
         * @brief 释放设备资源，无参数无额外前提。
         * @note 无。
         * @code
         * { P1PostprocessWorkspace work(samples,4096,0); }
         * @endcode
         */
        ~P1PostprocessWorkspace() noexcept;
        P1PostprocessWorkspace(const P1PostprocessWorkspace&) = delete; //!< 独占批资源。
        P1PostprocessWorkspace& operator=(const P1PostprocessWorkspace&) = delete; //!< 不复制。
        /*!
         * @brief 设备梯度与Fourier连续计算后一次下载最终字段。
         * @param[in] first 首单元。
         * @param[in] count 批长。
         * @param[in] temperature 温度。
         * @pre 合法非空切片，同设备global且温度已验证。
         * @return 独立主机结果。
         * @code
         * auto values = work.fields(0,n,t);
         * @endcode
         */
        std::vector<P1CellValue> fields(std::size_t first, std::size_t count, const Vector<double>& temperature);
        /*!
         * @brief 只下载区域统计，不下载逐单元结果。
         * @param[in] first 首单元。
         * @param[in] count 批长。
         * @param[in] temperature 温度。
         * @pre 同fields；保留原单block256归约次序。
         * @return 区域统计。
         * @code
         * auto stats = work.region(0,n,t);
         * @endcode
         */
        RegionStatistics region(std::size_t first, std::size_t count, const Vector<double>& temperature);

    private:
        struct Impl; //!< 静态样本借用、设备输入/输出/状态。
        std::unique_ptr<Impl> impl_; //!< 独占执行状态。
    };
} // namespace emberfield::thermal::detail
