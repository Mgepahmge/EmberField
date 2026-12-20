/**
 * @file include/Backend/Thermal/LinearSystem/CandidateEvaluation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理单个物理步内的变物性候选评估。
 *
 * @details 准备设备材料表与积分批次，重复接收同一自由度空间的候选温度。
 * 每次评估产生物性样本、单元贡献和真实残差。
 */
#pragma once
#include <Backend/Expression/ScalarFunction.cuh>
#include <Backend/Thermal/LinearSystem/CandidateAssembly.cuh>
#include <Core/DataStructure/Thermal/IntegrationView.cuh>
#include <limits>

namespace emberfield::systems {
    /**
     * @struct CandidateMaterialInput
     * @brief 借用待上传的导热率及可选热容表达式。
     *
     * @details 两个温区独立，端点有限且满足 0 <= min < max，包含两端。默认允许所有
     * 有限非负温度。两类程序均以绝对温度为实参。导热率在当前候选温度取值，
     * 瞬态热容沿旧步至候选温度求积。
     *
     * @par 容量表示与所有权
     * 稳态只使用 conductivity_ 及其温区。瞬态要求 capacity_ 有效，每种材料可选择
     * 直接积分体积热容，或把质量比热乘以正有限的常量密度后积分。
     * 调用方保持主机程序有效直至构造返回，之后评估器拥有自己的 CUDA 程序副本。
     */
    struct CandidateMaterialInput {
        const ScalarFunction& conductivity_; //!< 返回 W/(m·K) 的主机程序。
        std::array<double, 2> conductivityRange_{0, std::numeric_limits<double>::max()}; //!< 导热有效温区，单位 K。
        const ScalarFunction* capacity_ = nullptr; //!< 瞬态容量程序。
        std::array<double, 2> capacityRange_{0, std::numeric_limits<double>::max()}; //!< 热容有效温区，单位 K。
        thermal::CapacityRepresentation capacityRepresentation_ =
            thermal::CapacityRepresentation::volumetric; //!< 热容表示。
        double density_ = 1; //!< 质量比热换算所需的常量密度，单位 kg/m³。
    };

    /**
     * @struct CandidateCellInput
     * @brief 将体单元几何和材料选择关联到装配计划中的同序模板。
     *
     * @details 第 i 个记录对应符号计划的第 i 个体单元模板。积分表的局部基函数
     * 必须与模板的全局自由度列表逐项对应，评估器由二者构造节点插值描述。
     * 支持 P1 三角形与四面体。稳态至少采用一次精确规则，瞬态至少采用二次精确规则。
     * 两种模式均需基值用于温度插值。权重含几何映射测度，二维厚度在积分时施加一次。
     * 调用方负责几何表内容和局部编号的一致性，底层数组只需存活至构造返回。
     */
    struct CandidateCellInput {
        thermal::IntegrationView integration_; //!< 已准备的 P1 体积分视图。
        std::size_t material_; //!< 共享材料表下标。
        double sectionScale_; //!< 二维正有限厚度，三维为 1。
    };

    /**
     * @struct CandidateSampleBatch
     * @brief 借用最近一次成功评估的设备样本。
     *
     * @details 批内第 e 个单元对应装配计划的 firstCell_+e，其第 q 个样本位于
     * e*pointsPerCell_+q。返回记录只借用设备缓冲。稳态样本携带候选温度及导热率，
     * 瞬态样本还包含有效体积热容、焓差及求积误差估计。
     * 可在当前设备上消费样本或显式回读。下一次 evaluate 开始时旧样本即失效，
     * 即使本轮评估失败或底层缓冲地址保持一致。
     */
    struct CandidateSampleBatch {
        std::size_t firstCell_; //!< 批次首个体单元的全局装配下标。
        unsigned pointsPerCell_; //!< 每单元求积点数。
        const CudaBuffer<thermal::MaterialPointSample>& samples_; //!< 当前候选的设备样本。
    };

    /**
     * @class CandidateEvaluation
     * @brief 从节点温度评估一个完整的变物性候选。
     *
     * @details 在一个物理步内将节点温度映射为单元物性、全局候选方程和真实残差。
     * 调用方负责产生候选温度，决定收敛阈值和迭代策略。一次 evaluate 处理一个候选。
     *
     * @par 准备与分批
     * 构造在当前 CUDA 设备上传材料程序，并沿符号计划的体单元前缀创建连续批次。
     * 局部自由度数、积分点数、维数或精度阶改变时开始新批次，每批还受 maxBatchCells 限制。
     * 构造同时准备固定工况快照及数值缓冲，计算含截面尺度的活动体积。
     * 批次上限控制单批单元数。所有批次的工作区和样本都在实例生命周期内保留。
     *
     * @par 稳态、瞬态与数值更新
     * 稳态只计算导热。瞬态构造时将已接受旧步温度插值到积分点并保存，
     * 后续候选共用这份缓存。每次评估在已有缓冲上插值新温度、取样及积分，
     * 再由 CandidateAssembly 清零并重新散布本轮贡献。积分点数组、单元贡献和残差留在设备。
     * 评估返回自由节点残差范数及焓差功率误差估计。需要继续求解时可以直接用本轮装配
     * 结果构造冻结系统。每次构造冻结系统返回独立存储。
     *
     * @par 生命周期
     * 构造借用的主机输入只需在构造期间有效。使用同一实例的操作须在所属设备串行执行。
     * 每次 evaluate 都使上一候选的内部借用失效，包括输入校验失败的调用。
     * 材料取样或单元积分失败时可通过 CandidateAssemblyError 定位单元及适用的局部点。
     * 修正输入后可重新评估完整候选。已经按值返回的冻结系统可继续独立使用。
     *
     * @par 使用示例
     * @code{.cpp}
     * using namespace emberfield::systems;
     * const CandidateHistory history{acceptedTemperature, timeStep};
     * CandidateEvaluation evaluation(
     *     plan, cells, materials, convection, load, dofs, prescribed, history);
     * try {
     *     const auto check = evaluation.evaluate(candidateTemperature, enthalpyTolerance);
     *     if (check.freeNorm_ + check.enthalpyPowerError_ <= powerTolerance) {
     *         for (std::size_t i = 0; i < evaluation.batchCount(); ++i) {
     *             consumeSamples(evaluation.samples(i));
     *         }
     *     } else {
     *         const auto system = evaluation.buildFrozenSystem();
     *         solveFrozenSystem(system);
     *     }
     * } catch (const CandidateAssemblyError& error) {
     *     reportFailedElement(error.cell(), error.status());
     * }
     * @endcode
     * 输入为已准备的固定工况，candidateTemperature 已投影本步规定温度。
     * enthalpyTolerance 和 powerTolerance 由调用方确定，分别以 J/m³ 和 W 表示。
     * 三个示例回调由调用方提供，样本访问须在下一次评估前完成。
     *
     * @par 稳态调用
     * materials 中只需导热率及其温区。稳态调用省略 history 和焓差预算。
     * @code{.cpp}
     * emberfield::systems::CandidateEvaluation steady(
     *     plan, cells, materials, convection, load, dofs, prescribed);
     * const auto check = steady.evaluate(candidateTemperature);
     * @endcode
     */
    class CandidateEvaluation {
    public:
        /*!
         * @brief 准备一个物理步的候选评估工作区。
         *
         * @details 校验输入并创建固定装配资源，上传主机材料和积分数据。
         * 瞬态另外复制历史状态并生成旧步积分点温度。构造成功后等待首次评估。
         *
         * @param[in] plan 体单元模板在前、边界侧模板在后的装配计划。
         * @param[in] cells 与体单元模板前缀同序的积分视图及材料。
         * @param[in] materials 主机材料表，已解析表达式。
         * @param[in] convection 本步固定对流矩阵，与 plan 同模式。
         * @param[in] load 本步固定全局外载，单位 W。
         * @param[in] dofs 已排序的唯一规定温度下标。
         * @param[in] prescribed 相应规定温度，单位 K。
         * @param[in] history 瞬态历史，稳态省略。
         * @param[in] maxBatchCells 每个设备积分批次的单元数上限，取 1 至 INT_MAX，默认 4096。
         * @pre 主机视图内容及编号已经验证。设备输入使用当前设备的 Global 存储，
         * 与同一符号计划的编号一致，外部写入已经完成。
         * @throws std::invalid_argument 输入形状、材料、物理尺度或设备错误。
         * @throws std::overflow_error 活动体域体积不可表示。
         * @throws CudaError CUDA 分配、上传、插值或固定数据检查失败。
         */
        CandidateEvaluation(std::shared_ptr<const assembly::AssemblyPlan> plan,
                            std::span<const CandidateCellInput> cells,
                            std::span<const CandidateMaterialInput> materials, const Matrix& convection,
                            const Vector<double>& load, std::span<const std::uint64_t> dofs,
                            std::span<const double> prescribed, std::optional<CandidateHistory> history = {},
                            std::size_t maxBatchCells = 4096);
        /*! @brief 释放积分批次、设备材料程序及装配资源。 */
        ~CandidateEvaluation() noexcept;
        CandidateEvaluation(const CandidateEvaluation&) = delete; //!< 独占可写候选工作区。
        CandidateEvaluation& operator=(const CandidateEvaluation&) = delete; //!< 禁止复制执行状态。

        /*!
         * @brief 由候选节点温度更新设备工作区并计算真实残差。
         *
         * @details 先使旧借用结果失效。按批依次更新温度、物性和局部贡献，再计算
         * 全长未消元残差及自由行二范数。调用同步完成，成功后可读取本轮设备样本及残差。
         *
         * @param[in] temperature 已投影本步规定值的全局候选温度，单位 K。
         * @param[in] enthalpyTolerance 瞬态各点共同的焓差绝对预算，单位 J/m³，稳态忽略。
         * @return 自由行真实残差范数及焓差功率误差估计。
         * @throws CandidateAssemblyError 单元取样或积分失败。
         * @throws std::invalid_argument 温度存储、长度或焓差预算非法。
         * @throws std::overflow_error 装配或残差数值检查失败，包括候选违反规定温度。
         * @throws CudaError CUDA 执行或传输失败。内部数值缓冲可能已经写入。
         */
        [[nodiscard]] thermal::CandidateResidual evaluate(const Vector<double>& temperature,
                                                          double enthalpyTolerance = 0);
        /*!
         * @brief 从当前候选的装配形成已消元的冻结线性系统。
         * @return 独立拥有矩阵和右端的系统，可跨后续评估使用。
         * @throws std::logic_error 当前候选尚未成功评估。
         * @throws std::overflow_error 矩阵、右端组合或规定温度消元数值失败。
         * @throws CudaError CUDA 执行或传输失败。
         * @see CandidateAssembly::buildFrozenSystem
         */
        [[nodiscard]] LinearSystem buildFrozenSystem() const;
        /*!
         * @brief 借用全长未消元残差，保留规定温度行的反力。
         * @return 单位为 W 的设备向量，有效至下一次评估开始或对象销毁。
         * @throws std::logic_error 当前候选尚未成功评估。
         */
        [[nodiscard]] const Vector<double>& residual() const;
        /*!
         * @brief 读取准备时计算的活动体域体积。
         * @return 物理权重乘实体截面尺度的总和，单位 m³。
         */
        [[nodiscard]] double volume() const noexcept;
        /*!
         * @brief 查询评估器准备时保存的物理步长。
         * @return 瞬态返回以 s 表示的正有限实际步长，稳态返回空值。
         */
        [[nodiscard]] std::optional<double> timeStep() const noexcept;
        /*!
         * @brief 查询设备积分批次的固定数量。
         * @return 按体单元顺序创建的批数，也是 samples 可接受的下标上界。
         */
        [[nodiscard]] std::size_t batchCount() const noexcept;
        /*!
         * @brief 借用成功候选的指定批次样本。
         * @param[in] batch 批次零基下标。
         * @return 本轮设备样本借用视图，有效至下一次评估开始或对象销毁。
         * @throws std::logic_error 没有成功候选。
         * @throws std::out_of_range 批次下标越界。
         */
        [[nodiscard]] CandidateSampleBatch samples(std::size_t batch) const;

    private:
        struct Impl; //!< 固定数据与设备工作区。
        std::unique_ptr<Impl> impl_; //!< 独占执行资源。
    };
} // namespace emberfield::systems
