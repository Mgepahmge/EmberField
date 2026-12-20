/**
 * @file include/Backend/Case/Postprocess.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将已接受的温度向量转换为内存结果、监测和热量报告。
 *
 * @details
 * 后处理计划共享原算例准备对象，复用可视化网格、监测定位与设备工作区。调用方选择是否生成场快照，监测和热平衡使用同一空间和时刻参数。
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
     * @brief 持有可重复使用的热结果几何、监测映射和设备工作区。
     *
     * @details
     * 构造时根据活动 P1
     * 空间准备可视化网格、单元几何与自然边界积分关联，将节点标签、空间点和区域选择预解析为可复用的监测数据。点监测保留局部自由度与插值权重，区域监测保留活动行集合。主机与设备预算均由算例的输出限制给出。
     *
     * @par 输入身份和结果
     * 每次计算接收按全局自由度排列的设备温度。时变结果须使用同源快照。热平衡还要求当前模型和参数快照具有相同身份，瞬态接受步提供前态和实际跨度。结果对象持有自身数据，场快照共享可视化网格，可以在计划释放后继续使用。工作区可移动并应串行使用。
     *
     * @par 场布局与诊断
     *
     * 输出网格将活动 P1 顶点及单元整理为可视化点和单元。temperature
     * 是节点场，派生的梯度和热通量是单元场。节点监测使用节点标签定位，坐标监测在母单元上插值，区域监测基于活动单元及其物理体积统计。常物性瞬态储能及热量闭合报告使用原始热模型。变物性路径可从接受温度生成节点温度和温度监测。当前温度梯度与热通量共用依赖导热率的设备场计算，适用于常物性模型。启用热平衡时保留
     * unavailable 状态，准备阶段会拒绝变物性热流和储能请求。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::problem::ThermalFields collectSteadyResults(
     *     const emberfield::problem::AssembledThermalModel& model,
     *     const emberfield::Vector<double>& acceptedTemperature) {
     *     emberfield::problem::ThermalPostprocessPlan postprocess(model.plan()->prepared());
     *     const auto locations = postprocess.monitorLocations();
     *     const auto result = postprocess.evaluate(model, acceptedTemperature, nullptr, std::nullopt,
     *                                              0, std::nullopt);
     *     (void)locations;
     *     return result;
     * }
     * @endcode
     */
    class ThermalPostprocessPlan {
    public:
        /*!
         * @brief 根据算例输出请求构建监测和场计算的长期资源。
         *
         * @details
         * 核对活动点数、单元数、几何、边界缓存和批工作区预算。建立米制可视化网格，准备活动单元及外侧数据。节点监测验证标签属于活动域，坐标监测定位到活动闭包，区域监测解析选择器并取活动域交集。定位成功后可针对同一算例复用这些映射。
         * 沿活动行的材料映射读取常量导热系数，供后续计算热流密度。瞬态还按与组装相同的规则
         * 取得体积热容，供储热项计算。构造阶段将这些数值存入单元样本，后续计算复用该样本。
         * 体热源和自然边界的初始样本使用瞬态起点或稳态零时刻的公式值。时变后处理
         * 通过与数值模型同源的参数快照取得当前工况。
         *
         * @par 建立位置与工作区
         *
         * 点和节点监测在构造时确定关联和权重，区域监测预先保存活动行。预算检查覆盖主机数据、自然边界缓存和批工作区，避免在每帧重新查找网格成员。构造失败时通过异常报告预算、几何或监测位置问题。
         *
         * @param[in] prepared 非空的联合准备对象，计划共享其所有权。
         * @throws std::invalid_argument 对象为空、监测无法定位或区域选择失败。
         * @throws std::domain_error 初始化样本的时间表达式求值失败。
         * @throws std::length_error 输出预算不足或计数溢出。
         * @throws fem::EvaluationError 几何或积分准备失败。
         * @throws CudaError 无法准备设备工作区。
         */
        explicit ThermalPostprocessPlan(std::shared_ptr<const PreparedThermalCase> prepared);
        ~ThermalPostprocessPlan() noexcept; //!< 自动释放主机状态，不写文件。
        ThermalPostprocessPlan(ThermalPostprocessPlan&&) noexcept; //!< 移动独占状态。
        ThermalPostprocessPlan& operator=(ThermalPostprocessPlan&&) noexcept; //!< 移动赋值。
        ThermalPostprocessPlan(const ThermalPostprocessPlan&) = delete; //!< 禁止复制。
        ThermalPostprocessPlan& operator=(const ThermalPostprocessPlan&) = delete; //!< 禁止复制。
        /*!
         * @brief 查询本计划复用的可视化网格。
         * @return 网格的共享指针引用。
         */
        const std::shared_ptr<const field::VisualizationGrid>& grid() const noexcept;
        /*!
         * @brief 导出已解析的监测位置。
         * @return 按监测定义顺序复制的定位信息。
         */
        std::vector<MonitorLocation> monitorLocations() const;
        /*!
         * @brief 生成指定状态的节点温度和所请求的单元场。
         *
         * @details
         * 先核对温度的维度、物理约束及时间身份。温度回读为节点开尔文值。若请求温度梯度或热通量，则按输出批大小从同一温度求
         * P1 单元值，每项输出三个分量，单位分别为 K/m、W/m²。返回的快照持有主机场数据并共享可视化网格。
         *
         * @par 初始帧与采样顺序
         *
         * 瞬态初始场使用步号 0
         * 和有限时间，稳态传空时刻。节点温度与结果网格点一一对应，三分量单元数组按结果网格单元序排列。输入温度须满足当前参数所对应的精确规定值。
         *
         * @param[in] temperature 同源全空间设备温度，单位 K。
         * @param[in] step 结果步号，初始帧用零。
         * @param[in] time 瞬态有限时刻，单位 s，稳态为空。
         * @param[in] initial 是否标记为初始帧。
         * @param[in] state 同源参数快照。时变算例需要提供，且时刻与 time 一致。
         * @return 带网格、步号、采样类别和场数组的快照。
         * @throws std::invalid_argument 温度维度、约束、时间或快照身份不合法。
         * @throws std::overflow_error 单元派生场不可表示。
         * @throws CudaError 设备计算或回读失败。
         */
        field::FieldSnapshot evaluateThermalFields(const Vector<double>& temperature, std::uint64_t step,
                                                   std::optional<double> time, bool initial = false,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 在给定温度上计算算例定义的监测量。
         *
         * @details
         * 校验当前温度与规定值后，把预定位的节点和坐标监测组织成设备插值样本。区域监测沿选定活动单元分批归约，并按定义选择温度极值、平均值或储能。结果保持监测定义及各区域统计项的顺序，温度单位
         * K，储能单位 J。
         *
         * 节点采样由一个全局自由度给出，坐标采样用预存局部插值权重。区域平均值按物理体积加权。单个区域定义若配置多个统计量，会按其配置顺序返回多条带同一
         * ID 的值。
         *
         * @param[in] temperature 按全局编号排列的设备温度。
         * @param[in] state 可选同源快照，时变算例必需。
         * @return 按定义顺序组织的监测结果。
         * @throws std::invalid_argument 温度、约束或来源不匹配。
         * @throws std::overflow_error 监测值不可表示。
         * @throws CudaError 插值、归约或回读失败。
         */
        std::vector<MonitorValue> evaluateMonitors(const Vector<double>& temperature,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 计算模型的离散功率、热收支及容差状态。
         *
         * @details
         * 核对模型来自本计划共享的准备对象，且 state
         * 指向模型确切持有的快照。瞬态非初始结果需要前态温度与正有限跨度，有时变快照时还检查前后计划及时间差。稳态和初始路径省略历史向量与跨度。
         *
         * 启用热平衡时，从离散矩阵和载荷求功率，结合体源、自然边界和规定温度反力汇总。体源与自然边界使用同一时刻快照取样。按算例的绝对及相对容差记录闭合结果。禁用时返回默认报告。
         *
         * @par 功率符号及初始状态
         *
         * 规定温度的外向功率取受约束行残差和的相反数。瞬态储热功率来自 M
         * 乘前后温差，再除以实际跨度。闭合误差为储热功率、规定热流、对流和规定温度反力之和减去体源功率，报告以 W
         * 表示。容差采用绝对项加相对项乘各功率绝对值的最大值，超出时返回 warning
         * 状态。初始报告可以包含储能、热源与自然边界功率，闭合误差需在接受步上计算。
         *
         * @param[in] model 同源未消元热模型。
         * @param[in] temperature 当前全空间设备温度，单位 K。
         * @param[in] previous 瞬态非初始步的历史温度，其余情形为空。
         * @param[in] dt 瞬态非初始步的实际跨度，单位 s。
         * @param[in] initial 是否求初始状态的报告。
         * @param[in] state 模型持有的确切参数快照，可为空。
         * @param[in] previousState 历史温度对应的同源快照。
         * @return 各功率分量、可用的闭合误差及容差结论。
         * @throws std::invalid_argument 模型、温度、约束、历史或快照不相容。
         * @throws std::overflow_error 功率、误差或容差不可表示。
         * @throws CudaError 设备计算或回读失败。
         */
        HeatBalanceReport evaluateHeatBalance(const AssembledThermalModel& model, const Vector<double>& temperature,
                                              const Vector<double>* previous, std::optional<double> dt,
                                              bool initial = false, const EvaluatedThermalState* state = nullptr,
                                              const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 汇总当前温度结果的场、极值、监测和热平衡。
         *
         * @details
         * 先核对结果时刻及快照。生成场时直接从节点温度数组读取极值。省略场时用设备工作区分批归约极值。随后计算监测和热平衡。所有结果使用同一温度和参数快照，调用者可将返回值交给结果发布层。
         *
         * includeFrame 为 false
         * 时仍执行极值归约、监测和热平衡，可以用于只记录时序摘要的调用。启用场输出时，主机节点数组通过快照继续持有，结果网格由共享指针保留。
         *
         * @param[in] model 同源未消元热模型。
         * @param[in] temperature 当前全空间设备温度，单位 K。
         * @param[in] previous 瞬态非初始步所需的历史温度。
         * @param[in] dt 瞬态非初始步的实际跨度，单位 s。
         * @param[in] step 结果步号，初始状态用零。
         * @param[in] time 瞬态结果时刻，单位 s，稳态为空。
         * @param[in] initial 是否计算瞬态初始结果。
         * @param[in] includeFrame 是否创建完整场快照。
         * @param[in] state 由 model 持有的确切参数快照，常量模型可为空。
         * @param[in] previousState 与前态温度同源的参数快照。
         * @return 可选场快照与本次计算的极值、监测和热平衡。
         * @throws std::invalid_argument 温度、时间、模型或快照不相容。
         * @throws std::overflow_error 后处理结果不可表示。
         * @throws CudaError 设备计算或回读失败。
         */
        ThermalFields evaluate(const AssembledThermalModel& model, const Vector<double>& temperature,
                               const Vector<double>* previous, std::optional<double> dt, std::uint64_t step,
                               std::optional<double> time, bool initial = false, bool includeFrame = true,
                               const EvaluatedThermalState* state = nullptr,
                               const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 从瞬态数值状态读取确切的末态模型与快照并汇总结果。
         *
         * @details
         * 使用 numeric
         * 中的同一份快照取得结果时刻及规定温度，转交模型重载。候选步需提供已接受前态和正跨度，初始结果用步号零并省略前态和跨度。
         *
         * @param[in] numeric 已组装的瞬态数值状态。
         * @param[in] temperature 与其时刻对应的全空间设备温度。
         * @param[in] previous 历史设备温度，初始结果为空。
         * @param[in] previousState 与历史温度及演化计划匹配的快照。
         * @param[in] dt 候选步实际跨度，初始结果为空。
         * @param[in] step 结果步号。
         * @param[in] initial 是否标记初始状态。
         * @param[in] includeFrame 是否生成完整场快照。
         * @return 可选场快照、极值、监测与热平衡。
         * @throws std::logic_error numeric 已被移出。
         * @throws std::invalid_argument 模型、温度、步号或历史不相容。
         * @throws std::overflow_error 后处理结果不可表示。
         * @throws CudaError 设备计算或回读失败。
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
