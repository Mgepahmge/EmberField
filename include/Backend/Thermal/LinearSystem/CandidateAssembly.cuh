/**
 * @file include/Backend/Thermal/LinearSystem/CandidateAssembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 复用装配和求残差资源，准备同一物理步的变物性候选。
 *
 * @details CandidateAssembly 持有本步固定工况及可重复使用的设备装配资源。
 * 调用方提交当前候选对应的局部积分结果，由本接口完成全局装配和残差验证。
 * 同一份成功装配可继续用于构造冻结系统。
 */
#pragma once
#include <Backend/Thermal/LinearSystem/Operations.cuh>
#include <Core/DataStructure/Thermal/CandidateResidual.cuh>
#include <Core/DataStructure/Thermal/MaterialElement.cuh>
#include <optional>

namespace emberfield::systems {
    /**
     * @struct CandidateElementBatch
     * @brief 借用连续体单元对应的一组设备局部贡献。
     *
     * @details 设首单元为 firstCell_，单元数为 status_.size()，本批覆盖以二者确定的半开区间。
     * 各单元矩阵按行主序拼接，局部向量按自由度顺序拼接。矩阵和向量长度分别由符号计划中
     * matrixOffsets() 和 vectorOffsets() 在切片两端的差给出，不能按全局自由度数定长。
     *
     * @par 模式与借用
     * 稳态提供导热矩阵和逐单元状态，两个瞬态指针均为空。瞬态额外提供同序一致容量与有向焓差，
     * 状态还携带每单元焓差误差估计。所有缓冲由调用方持有，在 evaluate 返回前保持有效且只读。
     */
    struct CandidateElementBatch {
        std::size_t firstCell_; //!< 在符号计划中首个体单元的零基编号。
        const CudaBuffer<thermal::MaterialElementStatus>& status_; //!< 本批逐单元状态和误差估计。
        const CudaBuffer<double>& conductivity_; //!< 按单元连续存放的局部导热矩阵。
        const CudaBuffer<double>* capacity_; //!< 局部一致容量矩阵，稳态为空。
        const CudaBuffer<double>* storage_; //!< 局部有向焓差向量，稳态为空。
    };

    /**
     * @struct CandidateHistory
     * @brief 描述构造瞬态装配器时使用的历史状态。
     *
     * @details 历史温度按装配全局编号存放，必须与本步焓差取样所用旧温度一致。
     * 装配器构造时复制历史温度，调用方只须在构造完成前保留此处借用的向量。
     * 步长采用本次候选步的实际长度，也用于容量矩阵和焓差向量的尺度换算。
     */
    struct CandidateHistory {
        const Vector<double>& previous_; //!< 上一已接受步的全局温度。
        double timeStep_; //!< 本候选物理步的实际长度，单位 s。
    };

    /**
     * @class CandidateAssemblyError
     * @brief 报告首个不可用于全局装配的体单元。
     *
     * @details 单元编号按装配计划的体单元顺序保存，可用于查回算例单元。
     * 当状态为 invalidSample 时，状态中的点号定位该单元内首个非法求积样本。
     * 调用方可进一步使用原物性样本获取材料字段和焓差诊断。
     */
    class CandidateAssemblyError : public std::runtime_error {
    public:
        /*!
         * @brief 记录体单元编号及单元积分诊断。
         * @param[in] cell 装配计划中的零基体单元编号。
         * @param[in] status 原始单元状态，按值保存。
         */
        CandidateAssemblyError(std::size_t cell, thermal::MaterialElementStatus status);

        /*! @brief 返回符号计划中的零基体单元编号。 */
        [[nodiscard]] std::size_t cell() const noexcept { return cell_; }

        /*! @brief 返回单元状态及适用时的失败求积点下标。 */
        [[nodiscard]] thermal::MaterialElementStatus status() const noexcept { return status_; }

    private:
        std::size_t cell_; //!< 首个失败的体单元编号。
        thermal::MaterialElementStatus status_; //!< 原始单元积分诊断。
    };

    /**
     * @class CandidateAssembly
     * @brief 持有一个物理步内可反复使用的变物性全局装配资源。
     *
     * @details 构造时保存本步对流矩阵、总外载、规定温度及可选历史温度快照。
     * 每次 evaluate 使用候选温度对应的局部贡献，返回自由行残差范数及焓差功率误差估计。
     * 上层据此决定接受候选还是继续迭代。
     *
     * @par 首轮与后续候选
     * 初猜先投影到本步规定温度，再按投影后的温度取样和积分。首次 evaluate 形成首个全局候选。
     * 若需要求解线性子问题，buildFrozenSystem 直接使用该次装配。后续候选在同一 CSR 模式中
     * 清零并覆盖体单元贡献，复用符号计划、受预算约束的散布缓存以及绑定空间矩阵的乘法资源。
     * 几何表与局部取样缓冲由调用方管理。
     *
     * @par 稳态与瞬态
     * 两种模式均叠加本步固定对流矩阵。稳态只更新导热项。瞬态还更新一致容量矩阵与节点焓差。
     * 真实残差使用实际候选焓差除以步长，冻结系统使用本轮一致容量与历史温度构造后向 Euler 方程。
     * 规定温度消元只用于冻结系统，全长真实残差保留约束反力。
     *
     * @par 生命周期与失败
     * 每次 evaluate 会使先前候选失效。装配或残差失败后，可用完整的新批次重试。
     * 实例应在创建它的设备上串行调用。residual 借用本轮工作向量，有效期至下次 evaluate
     * 或实例销毁。冻结系统按值返回并独立拥有其缓冲，后续清零和装配不会改写它。
     *
     * @par 使用示例
     * @code{.cpp}
     * using namespace emberfield::systems;
     * const CandidateHistory history{previousTemperature, timeStep};
     * CandidateAssembly assembly(plan, cellCount, convection, load, dofs, prescribed, history);
     * try {
     *     const auto check = assembly.evaluate(batches, candidateTemperature);
     *     if (check.freeNorm_ + check.enthalpyPowerError_ > tolerance) {
     *         const auto frozen = assembly.buildFrozenSystem();
     *         solveFrozenSystem(frozen);
     *     } else {
     *         recordReactions(assembly.residual(), dofs);
     *     }
     * } catch (const CandidateAssemblyError& error) {
     *     reportFailedElement(error.cell(), error.status());
     * }
     * @endcode
     * batches 是当前候选温度对应的设备积分结果，tolerance 是调用方确定的功率阈值。
     * 示例中的求解、反力处理和错误报告函数由调用方提供。稳态构造省略 history，
     * 批次的容量及蓄热指针同时置空。
     */
    class CandidateAssembly {
    public:
        /*!
         * @brief 准备固定工况与可复用装配资源。
         *
         * @details 在当前设备创建独立的数值累加器和空间矩阵，校验对流 CSR 模式，
         * 复制固定工况，再把规定温度展开为按全局自由度索引的掩码和数值表。
         * 瞬态额外准备容量与焓差累加器。构造结束时尚未发布候选。
         *
         * @param[in] plan 体单元在前、边界侧在后的装配计划。
         * @param[in] cellCount 计划中的体单元数量，必须为正。
         * @param[in] convection 与计划 CSR 模式相同的本步对流矩阵，无对流时给零值矩阵。
         * @param[in] load 本步固定全局热载荷。
         * @param[in] dofs 严格递增的规定温度自由度下标。
         * @param[in] prescribed 与 dofs 同序的非负有限规定温度。
         * @param[in] history 瞬态历史及步长，稳态省略。
         * @pre 设备输入采用当前设备的 Global 存储，外部写入已经完成。
         * @throws std::invalid_argument 计划、模式、设备、固定载荷、约束或历史温度非法。
         * @throws CudaError 设备分配、复制或检查失败。
         */
        CandidateAssembly(std::shared_ptr<const assembly::AssemblyPlan> plan, std::size_t cellCount,
                          const Matrix& convection, const Vector<double>& load, std::span<const std::uint64_t> dofs,
                          std::span<const double> prescribed, std::optional<CandidateHistory> history = {});

        /*! @brief 释放设备缓冲和相关执行资源。 */
        ~CandidateAssembly() noexcept;
        CandidateAssembly(const CandidateAssembly&) = delete;
        CandidateAssembly& operator=(const CandidateAssembly&) = delete;

        /*!
         * @brief 装配当前候选并计算真实残差。
         *
         * @details 先撤销前次候选的可用状态，再按批归约单元错误和瞬态焓差误差。
         * 批次成功覆盖体单元后，清零累加器并按同一符号计划散布局部贡献。
         * 与固定对流合并后计算全长残差，在独立工作向量中将约束行置零以计算二范数。
         * 全部检查通过后，本轮残差和装配结果才可供其他成员函数使用。
         *
         * @param[in] batches 按首单元递增的连续非空设备切片，合起来恰好覆盖全部体单元。
         * @param[in] temperature 与局部样本对应的候选温度，已满足本步规定温度。
         * @return 自由节点范数及焓差功率误差估计。
         * @throws CandidateAssemblyError 某个单元积分失败。
         * @throws std::invalid_argument 切片、设备或输入模式不匹配。
         * @throws std::overflow_error 装配或残差数值校验失败。
         * @throws CudaError 设备执行、同步或数据传输失败。
         */
        [[nodiscard]] thermal::CandidateResidual evaluate(std::span<const CandidateElementBatch> batches,
                                                          const Vector<double>& temperature);

        /*!
         * @brief 从最近一次成功候选直接构建并消元冻结线性系统。
         *
         * @details 令 A_s 为当前导热与固定对流之和，f 为固定外载。
         * 稳态从 A_s 和 f 构造系统。瞬态使用 A_s+M/dt 和 f+(M/dt)*Tprev，
         * M 为当前候选对应的一致容量矩阵。最后按本步规定温度消元。
         * 可以针对同一个成功候选反复构建，每次返回独立系统。
         *
         * @return 独立持有的消元矩阵和右端。
         * @throws std::logic_error 没有成功候选。
         * @throws std::overflow_error 系统组合或消元结果不可表示。
         * @throws CudaError 设备操作失败。
         */
        [[nodiscard]] LinearSystem buildFrozenSystem() const;

        /*!
         * @brief 借用最近一个成功候选的全长未消元残差。
         * @return 含规定温度节点反力的设备向量，单位 W，有效至下一次 evaluate 或对象销毁。
         * @throws std::logic_error 没有成功候选。
         */
        [[nodiscard]] const Vector<double>& residual() const;

    private:
        struct Impl; //!< 隐藏可写的设备工作区和装配计划借用。
        std::unique_ptr<Impl> impl_; //!< 独占当前物理步的候选状态。
    };
} // namespace emberfield::systems
