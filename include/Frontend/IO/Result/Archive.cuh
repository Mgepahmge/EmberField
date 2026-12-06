/**
 * @file include/Frontend/IO/Result/Archive.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 管理热算例输出目录的独占会话、步发布和结束状态。
 *
 * @details
 * 归档将步记录、监测、边界热量和可选 VTU 帧组织为可读结果。run-summary.json 记录已提交的帧和表格前缀，瞬态 PVD
 * 引用已写出的场文件。
 */
#pragma once
#include <Core/DataStructure/Solver/SolveResult.cuh>
#include <Frontend/IO/Result/Metadata.cuh>
namespace emberfield::io {
    using problem::StepRecord;
    /**
     * @class emberfield::io::ResultArchive
     * @brief 管理一个输出目录与一次运行的结果发布。
     *
     * @details
     * 构造时获取目录锁并提交 running
     * 摘要。调用方串行登记数值接受状态，再发布相应后处理结果。瞬态初态可用步号零登记并发布，后续步号递增。可以逐步发布表格，同时按
     * shouldSave() 决定哪些步需要生成场快照。失败尝试可单独记录。
     *
     * @par 已接受与已持久化
     * accepted() 更新内存中的接受步，publishStep() 完成文件写入及摘要提交后才推进发布位置。读者可根据摘要中每张表的
     * committedRows 和 committedBytes 读取已提交前缀，并通过 frames
     * 得到已发布的帧。发生发布异常时，目录中可能留有未登记文件。
     *
     * @par 会话结束
     * 调用方用 finish()
     * 记录求解及输出的最终状态。析构释放目录锁。若工作流中途退出且没有成功终结，读取者应依据最新摘要判断运行状态。会话独占写入资源，禁止复制。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * void publishSingleAcceptedState(const std::filesystem::path& directory,
     *                          const std::filesystem::path& input,
     *                          const emberfield::io::ArchiveMetadata& metadata,
     *                          const emberfield::problem::StepRecord& record,
     *                          const emberfield::problem::ThermalFields& fields) {
     *     emberfield::io::ResultArchive archive(directory, input, metadata);
     *     archive.accepted(record.step_, record.time_);
     *     archive.publishStep(record, &fields, fields.snapshot_.has_value());
     *     archive.finish(true);
     * }
     * @endcode
     */
    class ResultArchive {
    public:
        /*!
         * @brief 获取输出目录独占会话并提交初始摘要。
         *
         * @details
         * 将输出目录转成绝对路径，检查根路径、输入文件位置、符号链接及 Windows
         * 重解析点。以旁侧锁目录协调写入。旧输出目录非空时，只有启用 overwrite 且旧摘要通过 EmberField
         * 身份检查才会备份到旁侧目录。
         *
         * 随后建立字段目录、步表以及启用的监测和热量表，写入起始日志和 running
         * 摘要。使用元数据中的输出预算限制写入。构造期间的文件操作会产生磁盘状态，例如旧目录已经备份后才发生写出错误。
         *
         * @param[in] directory 本次运行的目标目录。
         * @param[in] input 算例配置的文件路径，写入摘要并用于路径检查。
         * @param[in] metadata 同源文档、网格和已准备的发布元数据。
         * @throws std::invalid_argument 路径不安全，或旧目录不满足覆盖条件。
         * @throws std::runtime_error 目录已被其他会话锁定。
         * @throws std::length_error 旧摘要、归档内存或输出字节超出预算。
         * @throws std::filesystem::filesystem_error 文件系统操作失败。
         * @throws std::ios_base::failure 输出文件打开、写入或关闭失败。
         */
        ResultArchive(const std::filesystem::path& directory, const std::filesystem::path& input,
                      const ArchiveMetadata& metadata);
        ~ResultArchive() noexcept; //!< 只释放独占锁，不抛异常。
        ResultArchive(const ResultArchive&) = delete; //!< 不复制会话。
        ResultArchive& operator=(const ResultArchive&) = delete; //!< 不复制会话。
        /*!
         * @brief 在内存摘要登记数值已接受的步和时刻。
         *
         * @details
         * 步号须比上次登记的大。瞬态提供有限时刻，稳态传空时刻。该入口只更新接受步、时间和计数，持久化由后续摘要提交完成。
         *
         * @param[in] step 数值接受步号。
         * @param[in] time 瞬态时刻，单位 s，稳态为空。
         * @throws std::invalid_argument 步号重复或倒退，或时刻不适用。
         * @throws std::logic_error 会话已终结或已失效。
         */
        void accepted(std::uint64_t step, std::optional<double> time);
        /*!
         * @brief 发布初态、已接受步或失败尝试的记录。
         *
         * @details
         * 每次成功发布的步号须严格递增。提供 fields 时，步号须与最近登记的数值接受步相符。瞬态初态用第 0 步和 provided
         * 状态，接受态用 converged 状态并携带收敛结果和非负有限的复核残差。failedAttempt 应传空
         * fields。若提供快照，其步号、时刻和采样类别须与记录一致。
         *
         * @par 文件发布与失败边界
         * 需要场帧时，先写临时 VTU，再发布帧文件并更新瞬态
         * PVD。随后追加步、监测和热量表中的对应记录，以摘要提交记录前缀。进入文件发布后若发生异常，会话标记为失效并尝试截回表格和恢复
         * PVD。旧摘要仍界定已提交前缀，未登记的孤立帧可能保留。调用方可尝试用 finish() 记录输出失败。
         *
         * @param[in] record 待发布的步记录。
         * @param[in] fields 同一步的后处理结果，失败尝试传空。
         * @param[in] saveFrame 是否生成 VTU，开启时必须提供同源场快照。
         * @throws std::invalid_argument 步号、时刻、状态或快照不相容。
         * @throws std::logic_error 会话已终结、已失效或目标帧已存在。
         * @throws std::length_error 归档预算不足。
         * @throws std::filesystem::filesystem_error 文件系统操作失败。
         * @throws std::ios_base::failure 文件写入失败。
         */
        void publishStep(const StepRecord& record, const problem::ThermalFields* fields, bool saveFrame);
        /*!
         * @brief 在内存摘要更新一个协议阶段的耗时。
         * @param[in] stage input、preparation、assembly、solverSetup、solve、postprocess、output 或 total。
         * @param[in] seconds 非负有限秒数。
         * @throws std::invalid_argument 阶段未知或耗时取值非法。
         */
        void timing(const std::string& stage, double seconds);
        /*!
         * @brief 记录瞬态调度预检的内部事件和计划步数。
         *
         * @details
         * 更新摘要中的时间求值信息、追加日志并提交摘要。应在活动瞬态会话中使用与计算游标一致的计数。
         *
         * @param[in] eventCount 去重的内部时间节点数，排除起止端点。
         * @param[in] plannedStepCount 事件切分后的正计划步数。
         * @throws std::logic_error 会话不是活动瞬态会话，或计划步数为零。
         */
        void timeEvaluation(std::size_t eventCount, std::size_t plannedStepCount);
        /*!
         * @brief 写入运行诊断并更新内存摘要中的诊断计数。
         *
         * @details
         * 警告和错误分别计数，错误还更新最近错误记录。日志立即追加，摘要内容随下一次提交写出。
         *
         * @param[in] diagnostic 待记录诊断。
         * @param[in] stage 诊断产生的阶段标识。
         * @throws std::logic_error 会话已终结或已失效。
         */
        void addDiagnostic(const problem::Diagnostic& diagnostic, const std::string& stage);
        /*!
         * @brief 写入运行、求解及输出的最终状态，并提交摘要。
         *
         * @details
         * 归档已失效时将输出标为失败。只有成功且输出未失败时，运行才标为 completed。安全中断可记录
         * interrupted，其余失败填入代码、说明和最新接受步。日志与摘要提交成功后会话标记为终结，目录锁在对象析构时释放。
         *
         * @param[in] success 求解是否成功。
         * @param[in] code 失败或中断代码。
         * @param[in] message 运行结束说明。
         * @param[in] outputFailure 是否发生了输出失败。
         * @param[in] interrupted 是否收到安全中断请求。
         * @throws std::logic_error 重复终结已经结束的会话。
         * @throws std::length_error 摘要或日志超出预算。
         * @throws std::filesystem::filesystem_error 文件系统操作失败。
         * @throws std::ios_base::failure 文件写入失败。
         */
        void finish(bool success, std::string code = {}, std::string message = {}, bool outputFailure = false,
                    bool interrupted = false);

    private:
        struct Impl; //!< 模块内部清单、表格前缀和锁。
        std::unique_ptr<Impl> impl_; //!< 独占会话。
    };
    /*!
     * @brief 根据分析模式和帧计划决定是否保存 VTU。
     *
     * @details
     * 先校验显式间隔为正。稳态返回 true。瞬态初态采用 includeInitial_，默认
     * true。其余瞬态状态在步号为间隔的整数倍时保存，末态也可由 includeFinal_
     * 额外选中。该决定用于请求场快照和发布帧，后处理统计可随步记录独立发布。
     *
     * @param[in] options 前端发布选项。
     * @param[in] transient 是否为瞬态。
     * @param[in] step 已接受步号。
     * @param[in] final 是否为末态。
     * @param[in] initial 是否为瞬态初态。
     * @retval true 当前状态应生成 VTU。
     * @retval false 当前状态只需对应的非场输出。
     * @throws std::invalid_argument 显式间隔为零。
     */
    bool shouldSave(const PublicationOptions& options, bool transient, std::uint64_t step, bool final, bool initial);
} // namespace emberfield::io
