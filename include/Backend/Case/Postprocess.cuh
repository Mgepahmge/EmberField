/**
 * @file include/Backend/Case/Postprocess.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计划并执行热传导场、监测和热平衡计算。
 *
 * @details
 * 计划绑定同源的网格、有限元空间与监测定义，保存可重用的单元映射、定位结果和边界积分样本。
 * Core 根据借用的几何、温度、模型和工作区执行点定位、区域统计及热平衡核算。Backend 管理分批计算工作区、
 * 汇总监测值和诊断，并按请求发布内存中的场快照。
 *
 * 稳态和瞬态用同一接口，以时间、初态标记和可选历史向量表达计算上下文。结果以可供调用方保存的内存值返回，文件编码由
 * Frontend 决定。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Core/DataStructure/Case/Results.cuh>
#include <Core/DataStructure/Field/Snapshot.cuh>
namespace emberfield::problem {
    class EvaluatedThermalState;
    class ThermalNumericState;
    /**
     * @class emberfield::problem::ThermalPostprocessPlan
     * @brief 共享准备对象并复用静态映射和定位结果；不持有求解器或文件流。
     * @details 构造在求解前验证全部监测；P1体积分与Fourier运算采用有界GPU批次。
     * 独占实现禁止复制，移动后只允许赋值与析构；同实例不可并发evaluate。
     *
     * @par 重复计算
     * 监测位置及固定拓扑先行定位并复用。每次评估读取本状态的温度和物理量，按需要生成场数组及能量、区域或探针数据。
     *
     * @par 输入与输出
     * 温度和数值状态必须对应计划所用空间。对于只需要诊断的时刻，调用方可省略完整场构造。文件发布由上层调用方管理。
     *
     * @par 使用示例
     * @code{.cpp}
     * // prepared 来自已准备的稳态算例，model 是同一算例未消元的装配模型。
     * emberfield::problem::ThermalPostprocessPlan plan(prepared);
     * const auto report = plan.evaluate(model, temperature, nullptr, std::nullopt, 0, std::nullopt);
     * if (report.snapshot_) {
     *     const auto& frame = *report.snapshot_;
     *     // 使用 frame 读取节点温度及配置要求的派生场。
     * }
     * @endcode
     */
    class ThermalPostprocessPlan {
    public:
        /*!
         * @brief 建立静态身份与监测定位。
         *
         * @details
         * 用准备结果固定温度自由度、可视化点和活动单元的对应关系。根据输出预算预检主机与设备资源，再解析节点、空间点和区域监测的网格位置，准备分批计算的几何与边界缓存。
         *
         * 同一算例的多次求值可以复用这些静态映射。后续只需提供当前温度及对应的时变状态，返回的场快照可与计划分别持有。
         *
         * @throws std::invalid_argument 准备对象为空或输出定义无法匹配网格。
         * @throws std::length_error 预处理所需的容量超过配置限制。
         *
         * @param[in] prepared 非空同源上下文。
         * @pre 当前CUDA设备有效。
         * @note 无返回值。非法监测invalid_argument，超限length_error。
         * @code{.cpp}
         * ThermalPostprocessPlan p(prepared);
         * @endcode
         */
        explicit ThermalPostprocessPlan(std::shared_ptr<const PreparedThermalCase> prepared);
        ~ThermalPostprocessPlan() noexcept; //!< 自动释放主机状态，不写文件。
        ThermalPostprocessPlan(ThermalPostprocessPlan&&) noexcept; //!< 移动独占状态。
        ThermalPostprocessPlan& operator=(ThermalPostprocessPlan&&) noexcept; //!< 移动赋值。
        ThermalPostprocessPlan(const ThermalPostprocessPlan&) = delete; //!< 禁止复制。
        ThermalPostprocessPlan& operator=(const ThermalPostprocessPlan&) = delete; //!< 禁止复制。
        /*!
         * @brief 查询不可变网格，无参数无额外前提。
         * @return 共享所有权。
         * @code{.cpp}
         * auto g = p.grid();
         * @endcode
         */
        const std::shared_ptr<const field::VisualizationGrid>& grid() const noexcept;
        /*!
         * @brief 查询已解析监测位置，无参数无前提。
         * @return 拥有的类型化位置数组。
         * @code{.cpp}
         * auto s = p.monitorLocations();
         * @endcode
         */
        std::vector<MonitorLocation> monitorLocations() const;
        /*!
         * @brief 用同源温度向量重建可视化场快照。
         *
         * @details
         * 校验规定温度、点数和采样身份后，将节点温度传回主机并按可视化网格顺序保存。配置请求额外字段时，按单元批次重建
         * P1 温度梯度和热流， 每个单元的派生向量存为三个分量。
         *
         * 返回对象持有共享只读网格和本帧的数据，调用者可随后交给 Frontend
         * 输出。初态允许在瞬态中以步号零输出。定常快照的时间为空， 时变快照必须与关联的参数时刻一致。
         * @param[in] temperature 与计划同源且已满足当前规定温度的节点温度。
         * @param[in] step 可视化记录的步号。
         * @param[in] time 瞬态采样时间，稳态传空值。
         * @param[in] initial 是否标记为瞬态初始帧。
         * @param[in] state 可选时变参数，提供当前规定温度快照。
         * @pre 示例用于稳态，且温度向量属于计划对应的自由度布局。
         * @return 含节点温度及配置请求的单元派生场的快照。
         * @throws std::invalid_argument 参数时间、节点数或采样身份不匹配。
         *
         * @code{.cpp}
         * const auto frame = postprocess.evaluateThermalFields(temperature, 0, std::nullopt);
         * @endcode
         */
        field::FieldSnapshot evaluateThermalFields(const Vector<double>& temperature, std::uint64_t step,
                                                   std::optional<double> time, bool initial = false,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 按算例配置评估节点、空间点和区域监测。
         *
         * @details
         * 节点和空间点使用构造时定位的自由度与权重，将温度送入批量插值。区域监测按选定单元归约温度最值、体积积分或储热量，温度平均值由温度积分除以区域体积。
         *
         * 结果按配置顺序返回，每个区域统计量对应一条监测记录。计划保有固定映射，调用者提供与该网格相容的温度及可选时变参数。
         * @param[in] temperature 按计划自由度布局存放的节点温度。
         * @param[in] state 提供时变规定温度的可选参数快照。
         * @pre 监测计划与温度、时变参数属于同一个算例。
         * @return 带监测标识、字段、单位和数值的监测记录序列。
         * @throws std::invalid_argument 温度维数或参数来源不相容。
         * @throws std::overflow_error 监测结果不是有限值。
         *
         * @code{.cpp}
         * const auto readings = postprocess.evaluateMonitors(temperature, &numeric.parameters());
         * @endcode
         */
        std::vector<MonitorValue> evaluateMonitors(const Vector<double>& temperature,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 用未消元模型复核离散热量平衡。
         *
         * @details
         * 用空间矩阵作用于候选温度并扣除载荷。瞬态再用热容量矩阵计算温度变化率对应的储热功率；规定温度自由度上的残差用于恢复约束边界交换热量。体源、
         * 指定通量与对流分项使用当前时刻的参数和温度。
         *
         * 开启能量输出时生成各分项及平衡判据。存在热容量矩阵时可计算储热量；初态可以报告储热量而无需上一时刻温度。计算使用尚未施加消元的模型，
         * 时变参数指针须与模型持有的快照一致。
         * @param[in] model 本计划对应的未消元装配模型。
         * @param[in] temperature 当前满足约束的节点温度。
         * @param[in] previous 正常瞬态步的上一已接受温度，稳态或初态传空指针。
         * @param[in] dt 正常瞬态步的实际时间跨度，稳态或初态传空值。
         * @param[in] initial 是否按初态评估。
         * @param[in] state 模型持有的当前参数快照，固定模型传空指针。
         * @param[in] previousState 上一时刻参数，时变正常步必须提供。
         * @pre 示例中的稳态模型和温度来自同一准备对象。
         * @return 按算例输出配置填充的热量平衡报告。
         * @throws std::invalid_argument 模型、温度、参数身份或时间跨度不相容。
         *
         * @code{.cpp}
         * const auto report = postprocess.evaluateHeatBalance(steadyModel, temperature, nullptr, std::nullopt);
         * @endcode
         */
        HeatBalanceReport evaluateHeatBalance(const AssembledThermalModel& model, const Vector<double>& temperature,
                                              const Vector<double>* previous, std::optional<double> dt,
                                              bool initial = false, const EvaluatedThermalState* state = nullptr,
                                              const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 将同一温度状态的场、监测和热量平衡汇总为一份结果。
         *
         * @details
         * 先校验时间身份和自由度布局。请求可视化帧时从节点温度记录获得全局最值，省略帧时按单元批归约最值。两种路径都会继续计算配置的监测和热量平衡，
         * 调用者可以据此独立安排写帧频率。
         *
         * 模型形式由调用方提供时间和参数快照。数值状态形式取出同源模型和当前时刻后进入同一计算流程，可用于普通瞬态步或步号零的初态。成功返回后，
         * 结果由调用方保存或发布。
         * @param[in] model 本计划对应且尚未消元的装配模型。
         * @param[in] temperature 当前满足约束的温度。
         * @param[in] previous 普通瞬态步的上一接受温度，其余场景传空指针。
         * @param[in] dt 普通瞬态步的实际步长，其余场景传空值。
         * @param[in] step 结果步号，初态为零。
         * @param[in] time 瞬态结果时刻，稳态传空值。
         * @param[in] initial 是否评估瞬态初态。
         * @param[in] includeFrame 是否同时重建可视化字段。
         * @param[in] state 装配模型持有的当前参数，固定模型传空指针。
         * @param[in] previousState 与前一接受温度对应的参数快照。
         * @pre 普通瞬态步须同时提供匹配的前态与实际步长。
         * @return 温度最值、监测记录、热量平衡和可选的可视化场快照。
         * @throws std::invalid_argument 输入违反来源、时间或温度布局契约。
         *
         * @code{.cpp}
         * const auto results = postprocess.evaluate(model, temperature, nullptr, std::nullopt, 0, std::nullopt);
         * @endcode
         */
        ThermalFields evaluate(const AssembledThermalModel& model, const Vector<double>& temperature,
                               const Vector<double>* previous, std::optional<double> dt, std::uint64_t step,
                               std::optional<double> time, bool initial = false, bool includeFrame = true,
                               const EvaluatedThermalState* state = nullptr,
                               const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 将同一温度状态的场、监测和热量平衡汇总为一份结果。
         *
         * @details
         * 先校验时间身份和自由度布局。请求可视化帧时从节点温度记录获得全局最值，省略帧时按单元批归约最值。两种路径都会继续计算配置的监测和热量平衡，
         * 调用者可以据此独立安排写帧频率。
         *
         * 模型形式由调用方提供时间和参数快照。数值状态形式取出同源模型和当前时刻后进入同一计算流程，可用于普通瞬态步或步号零的初态。成功返回后，
         * 结果由调用方保存或发布。
         * @param[in] numeric 带同源装配模型、当前参数和时刻的数值状态。
         * @param[in] temperature 当前满足约束的温度。
         * @param[in] previous 普通瞬态步的上一接受温度，其余场景传空指针。
         * @param[in] previousState 与前一接受温度对应的参数快照。
         * @param[in] dt 普通瞬态步的实际步长，其余场景传空值。
         * @param[in] step 结果步号，初态为零。
         * @param[in] initial 是否评估瞬态初态。
         * @param[in] includeFrame 是否同时重建可视化字段。
         * @pre 普通瞬态步须同时提供匹配的前态与实际步长。
         * @return 温度最值、监测记录、热量平衡和可选的可视化场快照。
         * @throws std::invalid_argument 输入违反来源、时间或温度布局契约。
         *
         * @code{.cpp}
         * const auto results = postprocess.evaluate(numeric, temperature, &previous, &previousState, dt, step);
         * @endcode
         */
        ThermalFields evaluate(const ThermalNumericState& numeric, const Vector<double>& temperature,
                               const Vector<double>* previous, const EvaluatedThermalState* previousState,
                               std::optional<double> dt, std::uint64_t step, bool initial = false,
                               bool includeFrame = true);

    private:
        struct Impl; //!< 模块内部几何、定位和预算状态。
        std::unique_ptr<Impl> impl_; //!< 独占实现。
    };
} // namespace emberfield::problem
