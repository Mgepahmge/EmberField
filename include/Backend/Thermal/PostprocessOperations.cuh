/**
 * @file include/Backend/Thermal/PostprocessOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供温度插值、梯度、Fourier 热流和热统计操作。
 *
 * @details 公开入口验证样本及温度，调用 Core 的梯度、插值、功率积分和规约操作，然后返回主机结果。内部 P1
 * 工作区负责常驻或流式上传设备样本。
 *
 * 当调用方只请求统计时可复用设备中间结果并回传单个统计值；按单元输出字段时下载对应批次的完整结果。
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
     *
     * @details 以温度自由度和物理基函数梯度重建每个仿射 P1
     * 单元的常梯度，同时获得节点温度最值、温度积分和储热量。调用时读取设备温度，单元样本由主机上传。
     *
     * 返回值沿用单元输入次序，由调用者独立持有。对同一组样本需要反复求值时，可以由后处理计划复用设备工作区和不变的几何记录。
     *
     * @param[in] cells 有效单元数据。
     *
     * @param[in] temperature 同设备global状态。
     * @pre 当前设备与输入一致，无并发修改。
     *
     * @return 同序拥有的主机结果。
     * @throws std::invalid_argument 非法形状；CudaError设备失败；overflow_error非有限结果。
     * @code{.cpp}
     * auto v = evaluateP1Gradient(cells, t);
     * @endcode
     */
    std::vector<P1CellValue> evaluateP1Gradient(std::span<const P1CellSample> cells, const Vector<double>& temperature);
    /*!
     * @brief GPU计算q=-k gradT。
     *
     * @details
     * 对各单元的物理温度梯度乘以负的标量导热系数，计算三维分量表示的热流密度。对二维模型，输入仍以三个分量表达，调用者按模型设置面外梯度。
     *
     * 该入口以主机形式借用梯度和系数，返回主机热流。需要同时取得梯度和热流的批量后处理流程可以在设备工作区内完成组合。
     *
     * @throws std::invalid_argument 样本数不同或导热系数不为正。
     * @throws std::overflow_error 输入或输出非有限。
     *
     * @param[in] gradients 三分量扁平梯度。
     * @param[in] conductivity 每单元正系数。
     * @pre 同序有限。
     * @return 同序三分量热流，非有限抛overflow_error。
     * @code{.cpp}
     * auto q = applyFourierLaw(g, k);
     * @endcode
     */
    std::vector<std::array<double, 3>> applyFourierLaw(std::span<const std::array<double, 3>> gradients,
                                                       std::span<const double> conductivity);

    /*!
     * @brief GPU侧面功率积分的线性求值。
     *
     * @details
     * 将已经包含几何与积分权重的边界样本求成实际物理功率。每侧对有限数量的温度自由度做加权求和，并加上与温度无关的常数。
     *
     * 样本布局决定输出行号与边界的对应关系。向外功率约定由样本构造者固定，后续热平衡可按边界定义汇总。
     *
     * @throws std::invalid_argument 样本引用的温度自由度或采样布局非法。
     *
     * @param[in] samples 一批预积分项。
     *
     * @param[in] temperature 温度。
     * @pre 样本合法、当前设备一致。
     *
     * @return 逐侧向外功率；非法invalid_argument。
     * @code{.cpp}
     * auto p = integrateBoundaryPowerBatch(s, t);
     * @endcode
     */
    std::vector<double> integrateBoundaryPowerBatch(std::span<const BoundaryPowerSample> samples,
                                                    const Vector<double>& temperature);
    /*!
     * @brief GPU求和和选择DOF归约。
     *
     * @details
     * 对指定自由度取值后求和，选择为空时处理整个向量。重复索引逐次计入，同一个自由度若只应贡献一次需由调用者先去重。
     *
     * 归约在设备端完成，返回单个主机标量。可用于累计规定温度自由度的热反力功率或全部节点的储热量。
     *
     * @throws std::invalid_argument 选择索引越界或设备存储不相容。
     *
     * @param[in] values 设备数值。
     * @param[in] selected 空时归约所有，否则只归约指定索引。
     * @pre 当前设备一致、索引有效。
     * @return 有限总和；数值失败overflow_error。
     * @code{.cpp}
     * auto total = sumValues(v);
     * @endcode
     */
    double sumValues(const Vector<double>& values, std::span<const std::uint64_t> selected = {});

    /*!
     * @brief GPU归约一批区域单元。
     *
     * @details
     * 按输入单元的正体积及对应的温度与热量统计计算区域最值、总体积、温度积分和储热量。此调用适合单元统计已在主机可用的场景。
     *
     * 若需要区域平均温度，依据结果中的温度积分除以总物理体积。只需要区域统计且单元数据仍在设备时，可由后处理工作区避免回读逐单元结果。
     *
     * @throws std::invalid_argument 区域为空、长度不符或体积不为正。
     *
     * @param[in] values 同序重建值。
     *
     * @param[in] volumes 正单元体积。
     * @pre 非空等长有限数组。
     *
     * @return 五个标量；非法invalid_argument，非有限overflow_error。
     * @code{.cpp}
     * auto s = reduceRegion(v, volume);
     * @endcode
     */
    RegionStatistics reduceRegion(std::span<const P1CellValue> values, std::span<const double> volumes);

    /*!
     * @brief GPU gather及加权插值，只回读传感器标量。
     *
     * @details 样本指定已定位的节点自由度和非负权重。一点可以是单节点直读，也可以由包含该点的 P1
     * 单元提供重心权重，权重之和须在规定容差内为一。
     *
     * 本接口只执行已确定的插值，不重复做空间定位。读取设备温度后只回读每个输入样本对应的一个温度结果。
     *
     * @param[in] samples 已定位样本。
     * @param[in] temperature 当前全DOF温度。
     *
     * @pre global同设备。
     *
     * @return 同序温度。
     * @throws std::invalid_argument 非法索引/权重；数值/CUDA异常传播。
     * @code{.cpp}
     * auto v = interpolateTemperature(s, t);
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
     * @code{.cpp}
     * P1PostprocessWorkspace work(samples, 4096, 256 * 1024 * 1024);
     * @endcode
     */
    class P1PostprocessWorkspace {
    public:
        /*!
         * @brief 建立批工作区。
         *
         * @details
         * 从不可变主机样本借用固定几何与自由度布局，记录创建设备。样本能满足预算时创建常驻设备副本，否则在每批运行前将切片上传到重用空间。
         *
         * 批容量决定设备输出和临时输入的最大形状。调用者在整个运行过程中保持主机样本地址及内容有效，同一工作区内的场和统计操作须串行。
         *
         * @throws std::invalid_argument 批容量为零。
         *
         * @param[in] samples 静态样本借用。
         * @param[in] batchCapacity 最大批。
         * @param[in] cacheBytes 可选静态缓存字节上限，0禁用。
         * @pre 样本生命周期覆盖本对象。
         * @note 无，非法参数invalid_argument，CUDA错误传播。
         * @code{.cpp}
         * P1PostprocessWorkspace work(samples, 4096, 0);
         * @endcode
         */
        P1PostprocessWorkspace(std::span<const P1CellSample> samples, std::size_t batchCapacity,
                               std::size_t cacheBytes);
        /*!
         * @brief 释放设备资源，无参数无额外前提。
         * @note 无。
         * @code{.cpp}
         * {
         *     P1PostprocessWorkspace work(samples, 4096, 0);
         * }
         * @endcode
         */
        ~P1PostprocessWorkspace() noexcept;
        P1PostprocessWorkspace(const P1PostprocessWorkspace&) = delete; //!< 独占批资源。
        P1PostprocessWorkspace& operator=(const P1PostprocessWorkspace&) = delete; //!< 不复制。
        /*!
         * @brief 设备梯度与Fourier连续计算后一次下载最终字段。
         *
         * @details
         * 使用已有设备样本或上传当前切片，在设备上重建温度统计与温度梯度，并计算用于输出的热流信息。数值验证通过后一次回读整个批次。
         *
         * 返回向量独立持有单元结果，顺序与样本切片一致。下一次字段或统计计算可覆盖设备暂存，不会使已返回的主机值失效。
         *
         * @throws CudaError 设备批操作或结果回读失败。
         *
         * @param[in] first 首单元。
         * @param[in] count 批长。
         * @param[in] temperature 温度。
         * @pre 合法非空切片，同设备global且温度已验证。
         * @return 独立主机结果。
         * @code{.cpp}
         * auto values = work.fields(0, n, t);
         * @endcode
         */
        std::vector<P1CellValue> fields(std::size_t first, std::size_t count, const Vector<double>& temperature);
        /*!
         * @brief 只下载区域统计，不下载逐单元结果。
         *
         * @details 计算当前切片的 P1
         * 单元统计，再在同一设备工作区归约最值、温度积分、储热量和体积。主机接收一个统计值，适合在不保存逐单元场时汇总区域。
         *
         * 处理超过批容量的区域时，调用方分批归约。跨批可直接合并极值及累加积分、储热量和体积。
         *
         * @pre 样本切片非空且在范围内，长度不超过批容量，温度已经验证并位于所属设备。
         * @throws std::overflow_error 单元值或归约结果非有限。
         *
         * @param[in] first 首单元。
         * @param[in] count 批长。
         * @param[in] temperature 温度。
         * @return 区域统计。
         * @code{.cpp}
         * auto stats = work.region(0, n, t);
         * @endcode
         */
        RegionStatistics region(std::size_t first, std::size_t count, const Vector<double>& temperature);

    private:
        struct Impl; //!< 静态样本借用、设备输入/输出/状态。
        std::unique_ptr<Impl> impl_; //!< 独占执行状态。
    };
} // namespace emberfield::thermal::detail
