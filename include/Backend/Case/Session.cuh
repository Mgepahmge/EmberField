/**
 * @file include/Backend/Case/Session.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供内存热算例的准备入口与执行会话。
 *
 * @details
 * 准备入口串联绑定、温度空间和热几何条件准备。运行会话持有组装、求解及后处理资源，管理稳态候选或瞬态步的求解、复核和提交。调用方负责消费内存结果及决定何时停止。
 */
#pragma once
#include <Backend/Case/ComputeLimits.cuh>
#include <Backend/Case/Picard.cuh>
#include <Backend/Case/Postprocess.cuh>
#include <Backend/Case/SolveSession.cuh>
#include <Backend/Case/Temporal.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::CaseStageDiagnostics
     * @brief 保存一个准备阶段的标识及原诊断。
     *
     * @details
     * 阶段标识按运行次序为 binding、space 和 preparation。最后一项可能是本次执行到的失败阶段。
     */
    struct CaseStageDiagnostics {
        std::string stage_; //!< binding、space或preparation。
        Diagnostics diagnostics_; //!< 对应阶段的有界诊断。
    };

    /**
     * @struct emberfield::problem::CasePreparation
     * @brief 保存成功的联合准备对象和已执行阶段的报告。
     *
     * @details
     * prepared_ 为空时，可沿 diagnostics_
     * 查询执行到的阶段及错误。成功时报告仍可能包含警告。结果使用共享所有权，可直接传给会话或独立组装入口。
     */
    struct CasePreparation {
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 成功准备上下文或空。
        std::vector<CaseStageDiagnostics> diagnostics_; //!< 已运行阶段的诊断，保留阶段顺序。
    };

    /*!
     * @brief 从内存定义和网格准备后续计算共用的热上下文。
     *
     * @details
     * 按绑定、空间编号和联合准备的顺序执行，每个阶段使用自身预算并留下独立诊断。上游阶段未发布对象时，立即返回已有报告。联合准备成功时发布共享对象，供会话形成符号计划和数值模型。
     *
     * @par 诊断消费
     *
     * 依次保存 binding、space 和 preparation
     * 下的报告。若出现数据错误，最后一项通常是阻止进入下一阶段的报告。调用方可将每条诊断连同阶段交给日志、界面或其他内存消费者。prepared_
     * 为非空时可把结果交给 CaseSession、符号计划或独立取样入口。
     * 成功准备时根据活动材料记录所需的求解路径。稳态依据导热率，瞬态另检查所选热容。
     *
     * @param[in] definition 内存定义，成功绑定会保存快照。
     * @param[in] mesh 共享的不可变网格。
     * @param[in] limits 按阶段配置的预算，组装预算由后续会话使用。
     * @return 准备对象及实际执行阶段的报告。
     * @throws std::invalid_argument 某个已进入阶段的预算或阈值非法。
     * @throws std::logic_error 准备所依赖的内部不变量被破坏。
     * @see CaseSession
     */
    CasePreparation prepareCase(const CaseDefinition& definition, std::shared_ptr<const mesh::Mesh> mesh,
                                const CaseComputeLimits& limits = {});

    /**
     * @class emberfield::problem::CaseScheduleError
     * @brief 报告会话构造瞬态时间游标时的调度失败。
     *
     * @details
     * assemble() 包装初始化游标期间传播的标准异常，并保留原异常说明。调用方可用该类型区别调度失败与数值组装失败。
     */
    class CaseScheduleError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    /**
     * @class emberfield::problem::CaseSession
     * @brief 管理一次热算例运行的设备资源、候选与已接受历史。
     *
     * @details
     * 构造时共享准备对象并建立后处理和求解会话。assemble()
     * 为常物性稳态组装完整模型，为变物性稳态在零时刻组装外载与对流贡献。瞬态建立事件游标、起点工况和初温。已组装的瞬态会话可在首个候选前单独读取初始结果。
     *
     * @par 候选与接受
     * 每步依次调用 beginStep()、buildSystem()、setupSolve()，再按 needsPicard() 选择 solveNonlinear() 或
     * solve()。收敛后依次调用
     * check()、fields()、commitStep()。投影后的真实残差有限且不超过阈值才允许读取候选结果。fields()
     * 计算所请求结果，commitStep() 才推进时间并携带候选温度作为历史前态。稳态采用同样的接受流程，提交后没有下一候选。
     *
     * @par 资源复用和生命周期
     * 瞬态按参数变化复用已有组装数据，后向 Euler
     * 系统计划检查空间矩阵、容量和实际跨度。求解器按矩阵修订和跨度决定是否重新
     * setup。变物性候选在一个物理步内复用设备积分几何、材料程序和固定工况。每个冻结子问题按该轮矩阵准备线性求解。会话独占可写状态并串行使用。两个观察者均由调用方持有，须覆盖会话回调。返回的模型和步引用反映会话当前状态，跨步保留数据时应取得自己的值或共享所有权。
     *
     * @par 稳态、瞬态及观测
     *
     * 稳态的一次候选使用空时间槽。瞬态 start_ 对应的初始状态来自已验证初温，可用 fields(includeFrame, true)
     * 在开始第一步前取得。每个瞬态候选在步末冻结物理参数。下一时间候选可以用 nextStep()
     * 预览，表达式分段事件由游标管理。事件可能缩短实际跨度，组装与求解应使用同一个 TimeStep。
     *
     * 停止迭代时，调用方可以结束当前会话。迭代失败、残差复核失败或后处理抛出异常的候选都无法通过完整提交前置条件。组装模型和候选系统属于运行资源，fields()
     * 返回的场、监测及热平衡供上层保存或发布。热平衡的 warning 状态由调用方处理，提交契约检查的是残差和后处理是否完成。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <cmath>
     *
     * bool solvePreparedCase(
     *     std::shared_ptr<const emberfield::problem::PreparedThermalCase> prepared,
     *     const emberfield::problem::ThermalAssemblyOptions& options,
     *     std::vector<emberfield::problem::ThermalFields>& accepted) {
     *     emberfield::problem::CaseSession session(prepared, options);
     *     session.assemble();
     *
     *     while (session.beginStep()) {
     *         session.buildSystem();
     *         session.setupSolve();
     *         if (session.needsPicard()) {
     *             const auto report = session.solveNonlinear();
     *             if (report.status_ != emberfield::thermal::PicardStatus::converged) {
     *                 return false;
     *             }
     *         } else {
     *             const auto report = session.solve();
     *             if (report.status_ != emberfield::SolveStatus::Converged) {
     *                 return false;
     *             }
     *         }
     *
     *         const auto [residual, tolerance] = session.check();
     *         if (!std::isfinite(residual) || residual > tolerance) {
     *             return false;
     *         }
     *
     *         auto result = session.fields(true);
     *         session.commitStep();
     *         accepted.push_back(std::move(result));
     *     }
     *     return true;
     * }
     * @endcode
     */
    class CaseSession {
    public:
        /*!
         * @brief 建立后处理定位与求解配置，并借用可选观察者。
         *
         * @details
         * 构造时准备可视化网格、监测映射和后处理工作区，并根据线性配置选择求解器。符号及数值模型在 assemble() 中建立。
         *
         * @param[in] prepared 非空联合准备对象。
         * @param[in] options 后续符号及数值组装配置。
         * @param[in,out] progress 可空的组装观察者。
         * @param[in,out] iteration 可空的求解迭代观察者。
         * @pre 借用的观察者须覆盖会话中的回调。
         * @throws std::invalid_argument 准备对象为空，或后处理定位、求解器配置非法。
         * @throws std::length_error 后处理预算或求解器计数超限。
         * @throws CudaError 创建设备资源失败。
         */
        explicit CaseSession(std::shared_ptr<const PreparedThermalCase> prepared, ThermalAssemblyOptions options = {},
                             ProgressObserver* progress = nullptr, IterationObserver<double>* iteration = nullptr);
        ~CaseSession() noexcept; //!< 释放执行状态，无参数、额外前提或返回值。
        CaseSession(const CaseSession&) = delete; //!< 独占运行状态。
        CaseSession& operator=(const CaseSession&) = delete; //!< 禁止覆盖运行。
        /*!
         * @brief 组装稳态模型或建立瞬态起始模型。
         *
         * @details
         * 常物性稳态执行完整组装。变物性稳态在零时刻建立外载与对流贡献。瞬态建立事件计划与时间游标，组装起点参数对应的模型，并将规定的初温上传为历史向量。成功后可生成候选。组装异常可能留下部分运行资源，调用方可销毁会话并用原准备对象创建新会话。
         *
         * @par 启动后的状态
         *
         * 稳态模型可立即进入唯一候选。瞬态初始化还会把起始模型和参数保存在会话中，上传全温度空间初值后才形成可用于首步的历史。完成后
         * plannedSteps() 返回事件切分后的步数，eventCount() 返回区间内部事件数量。
         *
         * @throws std::logic_error 已存在组装模型。
         * @throws CaseScheduleError 初始化瞬态时间游标失败。
         * @throws std::invalid_argument 组装选项或参数快照无效。
         * @throws std::domain_error 瞬态起点的公式求值失败、工况值违反物理约束或规定温度冲突。
         * @throws std::length_error 组装预算不足。
         * @throws fem::EvaluationError 局部积分失败。
         * @throws CudaError 设备操作失败。
         */
        void assemble();
        /*!
         * @brief 开始一个尚未接受的稳态候选或瞬态时间步。
         *
         * @details
         * 稳态仅有一个可提交候选。瞬态读取游标候选，在步末时刻取样并组装相应数值模型。成功时清除上一候选的系统及检查标记，随后可构建系统。历史温度和游标要等
         * commitStep() 才推进。
         *
         * 瞬态成功时 step() 记录当前候选的编号、起止时刻和实际跨度。model()
         * 此时指向候选末态模型，前一接受温度仍供本步构建历史右端。重复预览 nextStep() 会沿当前已接受游标给出同一候选。
         *
         * @retval true 已开始候选。
         * @retval false 稳态已提交或瞬态已到终点。
         * @throws std::logic_error 尚未组装或已有待提交候选。
         * @throws std::domain_error 候选步末的公式求值失败、工况值违反物理约束或规定温度冲突。
         * @throws std::overflow_error 时间跨度或组装值不可表示。
         * @throws CudaError 候选组装设备操作失败。
         */
        bool beginStep();
        /*!
         * @brief 为已构建的候选系统准备求解器和初猜。
         *
         * @details
         * 向求解会话传递矩阵修订和可选实际步长。常物性瞬态可按配置使用上一个已接受温度，稳态使用零初猜。常物性分支随后调用
         * solve()。变物性分支在此登记候选已就绪，由 solveNonlinear() 建立初猜并在迭代中准备各个冻结线性系统。
         *
         * 求解会话在修订号及实际跨度均未变化时复用已有矩阵资源。候选初猜每次初始化，因此右端变化也能搭配原矩阵资源重新求解。
         *
         * @throws std::logic_error 系统未建立、没有候选或已经准备。
         * @throws std::invalid_argument 系统、预条件动作或历史向量不相容。
         * @throws CudaError 设备计划或向量初始化失败。
         */
        void setupSolve();
        /*!
         * @brief 为当前候选构造线性系统或准备变物性评估器。
         *
         * @details
         * 稳态检查分量锚定并施加规定温度。瞬态借用已接受温度和起点快照，以末态模型及实际跨度形成后向 Euler
         * 系统。空间矩阵、容量及确切跨度匹配时复用系统计划，再生成当前右端。
         *
         * 变物性分支先核对稳态各分量是否锚定，再准备活动材料的设备程序、积分几何、工况与约束映射。瞬态评估器同时取得已接受温度和实际跨度，供每轮计算焓差。
         *
         * 常物性系统矩阵计划的复用要同时匹配计划身份、空间矩阵地址、容量矩阵地址和精确实际跨度。即使命中，仍会从最新载荷、前态及末态规定温度重新形成右端。
         *
         * @throws std::logic_error 无候选或系统已建立。
         * @throws std::domain_error 稳态存在未锚定分量。
         * @throws std::invalid_argument 模型、前态或时间数据不相容。
         * @throws std::overflow_error 离散或消元结果不可表示。
         * @throws CudaError 设备系统构建失败。
         */
        void buildSystem();
        /*!
         * @brief 预览瞬态游标当前可提出的区间。
         * @return 当前候选步，抵达终点时为空。查询保留游标位置。
         * @throws std::logic_error 瞬态游标不可用。
         * @throws std::length_error 剩余步数预算不足。
         * @throws std::overflow_error 候选跨度不可表示。
         */
        std::optional<TimeStep> nextStep() const;
        /*!
         * @brief 求解当前候选并记录迭代收敛状态。
         *
         * @details
         * 使用本候选的系统右端，近似温度由内部求解会话持有。只有迭代收敛后才可投影并复核。未收敛时已接受历史仍停在原位置。
         *
         * 未收敛结果保留候选内部近似解，候选仍处于待解决状态。再次调用时以当前近似解为起点。只有 SolveStatus::Converged
         * 使 check() 可以继续执行。
         *
         * @return 求解结果，包括迭代状态、次数和残差信息。
         * @throws std::logic_error 未准备当前求解、候选已经收敛或当前材料路径要求调用 solveNonlinear()。
         * @throws CudaError 设备求解失败。
         */
        SolveResult<double> solve();

        /*!
         * @brief 查询是否应使用变物性步内求解入口。
         * @return 活动物性要求逐候选取样时为 true。构造后即可查询，整个会话期间保持一致。
         */
        [[nodiscard]] bool needsPicard() const noexcept;

        /*!
         * @brief 运行当前物理步的 Picard 迭代并保留收敛候选。
         *
         * @details
         * 瞬态从上一已接受温度开始，使用候选步末工况与实际跨度。稳态使用配置指定的统一初猜，省略时取规定温度极值的中点，或取正对流环境温度极值的中点。步内求解先投影规定温度，每轮从积分点物性构造冻结系统，并在新候选上复核真实残差。
         *
         * 收敛时会话持有候选温度，供 check() 和 fields()
         * 消费。取消、停滞、迭代用尽或冻结线性求解失败时，报告给出停止状态，已接受温度和时间保持在原位置。对同一个未收敛候选再次调用时，从该步的原始初猜重新开始。
         *
         * @param[in] cancelled 可空的取消谓词。返回 true 时请求在步内检查点停止，回调在本次调用期间借用。
         * @pre 当前候选需要变物性求解，且已成功调用 setupSolve()。
         * @return Picard 停止状态、外层接受阈值及已有的候选残差和线性诊断。收敛结果须经过 check() 和 fields()
         * 才能提交。
         * @throws std::logic_error 材料路径不符、候选未准备或已经收敛。
         * @throws std::domain_error 无法确定稳态初猜。
         * @throws systems::CandidateAssemblyError 积分点取样或变物性单元积分失败，异常保留活动单元下标和计算状态。
         * @throws CudaError 变物性求解的设备操作失败。
         * @see solvePicardStep
         */
        thermal::PicardReport solveNonlinear(const std::function<bool()>& cancelled = {});
        /*!
         * @brief 确认当前候选满足其求解路径的残差验收条件。
         *
         * @details
         * 常物性路径按当前步终点的约束值或稳态规定值投影温度。用实际系统重算残差范数，并与绝对容差和相对容差乘右端范数中的较大值比较。有限残差不超过阈值时才标记为通过。
         *
         * 变物性路径读取 Picard
         * 在投影后候选上得到的验收结果，返回自由行残差与焓差误差功率估计之和及外层阈值。返回的数值应由调用方读取以决定是否继续。失败候选在
         * fields() 和 commitStep() 的前置状态检查中被拒绝。
         *
         * @return 依次为当前路径的验收量和与其对应的阈值。
         * @throws std::logic_error 候选尚未收敛。
         * @throws std::invalid_argument 候选向量或约束数据无效。
         * @throws CudaError 投影或设备残差计算失败。
         */
        std::pair<double, double> check();
        /*!
         * @brief 计算瞬态初始结果或已通过残差复核的候选结果。
         *
         * @details
         * 初始路径仅在瞬态组装后、开启候选前且尚未提交时使用。候选路径要求 check()
         * 通过。常物性瞬态借用已接受前态及实际跨度计算热平衡。变物性候选支持节点温度和温度监测，已启用的热平衡记录为
         * unavailable。关闭场快照时仍返回极值、监测和热平衡记录。候选后处理成功后允许提交。
         *
         * @par 结果读取与提交
         *
         * 初始结果用步号 0，读取后仍可开始第一步。候选后处理成功记录完成标志，得到的结果在 commitStep()
         * 后仍可由调用方保留。热平衡和监测可以在没有场快照时正常生成。
         *
         * @param[in] includeFrame 为 true 时生成可视化场快照。
         * @param[in] initial 为 true 时读取步号零对应的瞬态初始结果。
         * @return 可选场快照、监测、热平衡和温度范围。
         * @throws std::logic_error 当前会话位置不允许读取所选状态。
         * @throws std::invalid_argument 后处理输入或时间身份不相容。
         * @throws std::overflow_error 后处理结果不可表示。
         * @throws CudaError 设备后处理失败。
         */
        ThermalFields fields(bool includeFrame, bool initial = false);
        /*!
         * @brief 提交已经复核且完成后处理的候选步。
         *
         * @details
         * 常物性瞬态先复制候选温度，再接受时间区间并更新历史。变物性瞬态在游标接受后将已持有的收敛温度移入历史。两条路径均将本步工况更新为历史快照。稳态将唯一候选标记为已提交。随后退出待提交状态，可再次查询是否还有后继候选。
         *
         * 游标接受成功后，下一步使用本次候选温度及其参数作为历史。会话保留最近读取的步信息，已接受与待提交状态由后续
         * beginStep() 和提交顺序管理。
         *
         * @throws std::logic_error 没有待提交候选，或尚未通过复核并完成后处理。
         * @throws CudaError 复制历史温度失败。
         */
        void commitStep();
        /*!
         * @brief 查询时间游标计数的计划步数。
         * @return 瞬态调度初始化后的实际计划步数，游标未建立时为 1。
         */
        std::size_t plannedSteps() const noexcept;
        /*!
         * @brief 查询分析区间内部的事件数。
         * @return 严格位于起止时刻之间的事件数量。稳态或演化计划未建立时为零。
         */
        std::size_t eventCount() const noexcept;
        /*!
         * @brief 借用会话当前保存的时间步槽。
         * @return 瞬态候选信息的引用，槽值会随候选切换更新。
         */
        const std::optional<TimeStep>& step() const noexcept;
        /*!
         * @brief 借用会话当前的已组装模型。
         * @pre 已成功调用 assemble()。
         * @return 当前模型的引用。变物性路径中的模型只含固定对流和外载，
         * 温度相关贡献由候选评估器持有。瞬态开始新候选时会更新模型。
         */
        const AssembledThermalModel& model() const noexcept;
        /*!
         * @brief 借用会话的后处理计划。
         * @return 可查询可视化网格和监测定位的只读引用。
         */
        const ThermalPostprocessPlan& postprocess() const noexcept;

    private:
        struct Impl; //!< 模型、计划、历史与候选状态。
        std::unique_ptr<Impl> impl_; //!< 拥有会话全部可变资源。
    };
} // namespace emberfield::problem
