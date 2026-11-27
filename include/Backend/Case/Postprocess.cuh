/**
 * @file include/Backend/Case/Postprocess.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 热后处理计划、物理身份映射、监测及未消元热平衡。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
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
     * @code
     * ThermalPostprocessPlan plan(prepared); auto g=plan.grid();
     * @endcode
     */
    class ThermalPostprocessPlan {
    public:
        /*!
         * @brief 建立静态身份与监测定位。
         * @param[in] prepared 非空同源上下文。
         * @pre 当前CUDA设备有效。
         * @note 无返回值。非法监测invalid_argument，超限length_error。
         * @code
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
         * @code
         * auto g=p.grid();
         * @endcode
         */
        const std::shared_ptr<const field::VisualizationGrid>& grid() const noexcept;
        /*!
         * @brief 查询已解析监测位置，无参数无前提。
         * @return 拥有的类型化位置数组。
         * @code
         * auto s=p.monitorLocations();
         * @endcode
         */
        std::vector<MonitorLocation> monitorLocations() const;
        /*!
         * @brief 独立重建配置所选场，不计算能量或监测。
         * @param[in] temperature 全DOF温度。
         * @param[in] step 步。
         * @param[in] time 瞬态时间。
         * @param[in] initial 初态。
         * @param[in] state 同源当前参数，时间表算例不可省略。
         * @pre 同源global有限非负状态。
         * @return 拥有场数组的快照，错误不发布部分结果。
         * @code
         * auto f=p.evaluateThermalFields(t,0,{},false);
         * @endcode
         */
        field::FieldSnapshot evaluateThermalFields(const Vector<double>& temperature, std::uint64_t step,
                                                   std::optional<double> time, bool initial = false,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 独立评估静态监测计划。
         * @param[in] temperature 同源温度。
         * @param[in] state 同源当前参数，时间表算例不可省略。
         * @pre global有限非负。
         * @return 全部监测值；设备或数值错误传播。
         * @code
         * auto v=p.evaluateMonitors(t);
         * @endcode
         */
        std::vector<MonitorValue> evaluateMonitors(const Vector<double>& temperature,
                                                   const EvaluatedThermalState* state = nullptr);
        /*!
         * @brief 独立评估未消元离散热量平衡。
         * @param[in] model 同源模型。
         * @param[in] temperature 当前温度。
         * @param[in] previous 紧邻前态或空。
         * @param[in] dt 实际步长或空。
         * @param[in] initial 是否给定初态。
         * @param[in] state 当前物理参数或空。
         * @param[in] previousState 历史物理参数或空。
         * @pre 瞬态接受态必须有前态和正dt，时间表算例必须提供匹配的快照。
         * @return 完整热量报告，超容差为warning；参数错误invalid_argument。
         * @code
         * auto e=p.evaluateHeatBalance(m,t,&old,.1);
         * @endcode
         */
        HeatBalanceReport evaluateHeatBalance(const AssembledThermalModel& model, const Vector<double>& temperature,
                                              const Vector<double>* previous, std::optional<double> dt,
                                              bool initial = false, const EvaluatedThermalState* state = nullptr,
                                              const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 评估完整一帧。
         * @param[in] model 未消元同源模型。
         * @param[in] temperature 接受的global温度。
         * @param[in] previous 瞬态前态，初态/稳态为空。
         * @param[in] dt 实际步长，初态/稳态为空。
         * @param[in] step 步号。
         * @param[in] time 瞬态物理时刻，稳态为空。
         * @param[in] initial 是否初态。
         * @param[in] includeFrame 是否生成完整主机场快照；false时仅回读批次统计与监测。
         * @param[in] state 同源当前参数或空。
         * @param[in] previousState 同源历史参数或空。
         * @pre 温度有限非负且满足规定值，当前设备一致。
         * @return 全部后处理成功的完整状态。
         * @throws std::invalid_argument 不同源或非法状态；数值、资源、CUDA异常传播。
         * @code
         * auto r=p.evaluate(m,t,&previous,dt,1,time);
         * @endcode
         */
        ThermalFields evaluate(const AssembledThermalModel& model, const Vector<double>& temperature,
                               const Vector<double>* previous, std::optional<double> dt, std::uint64_t step,
                               std::optional<double> time, bool initial = false, bool includeFrame = true,
                               const EvaluatedThermalState* state = nullptr,
                               const EvaluatedThermalState* previousState = nullptr);
        /*!
         * @brief 评估时变数值状态。
         * @param[in] numeric 当前模型与参数。
         * @param[in] temperature 当前温度。
         * @param[in] previous 历史温度或空。
         * @param[in] previousState 历史参数或空。
         * @param[in] dt 实际步长或空。
         * @param[in] step 实际编号。
         * @param[in] initial 是否初态。
         * @param[in] includeFrame 是否生成完整场。
         * @pre 同来源同设备。
         * @return 完整报告，错配invalid_argument，资源异常传播。
         * @code
         * auto f=p.evaluate(n,t,&old,&oldState,dt,1);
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
