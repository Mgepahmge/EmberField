/**
 * @file include/Core/DataStructure/Case/RunObserver.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义内存运行观察接口和进度事件传递边界。
 *
 * @details
 * 观察者由运行会话借用，可在阶段推进时同步接收数值和状态。实现者应在回调有效期内复制需保存的信息，并按接口约束处理取消或回调异常。
 */
#pragma once
#include <Core/DataStructure/Case/Progress.cuh>
#include <Core/DataStructure/Solver/IterationObserver.cuh>
#include <atomic>
#include <optional>
#include <string_view>

/**
 * @brief 提供算例运行与进度所需的值类型及观察接口。
 */
namespace emberfield::problem {
    /**
     * @class emberfield::problem::RunControl
     * @brief 在运行线程与控制端之间传递单向取消请求。
     *
     * @details 内部标志初始为 false。请求允许从另一个线程发出，
     * 重复请求保持标志为 true。读取及设置采用 relaxed 原子操作，
     * 用于传递取消意图。运行编排在安全边界查询标志，响应时机由编排决定。
     * 调用方让控制对象覆盖运行和请求线程的访问期。每次独立运行可构造新的控制对象。
     */
    class RunControl {
    public:
        /*!
         * @brief 将本次运行的取消标志置为 true。
         */
        void requestCancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }

        /*!
         * @brief 读取当前的取消请求标志。
         * @return 已观察到取消请求时为 true。
         */
        bool cancelled() const noexcept { return cancelled_.load(std::memory_order_relaxed); }

    private:
        std::atomic<bool> cancelled_{false}; //!< 跨线程传递的一次运行取消标志。
    };
    /**
     * @enum RunStage
     * @brief 当前运行阶段。
     */
    enum class RunStage {
        Loading, //!< 读取输入。
        Preparing, //!< 准备网格、绑定与计算模型。
        Assembling, //!< 组装。
        BuildingSystem, //!< 构建当前线性系统。
        SettingUp, //!< 准备求解器。
        Solving, //!< 执行迭代求解。
        Checking, //!< 复核求解结果。
        Postprocessing, //!< 计算输出场及诊断。
        Saving, //!< 写入结果。
        Finalizing, //!< 完成归档。
        Completed, //!< 正常结束。
        Failed, //!< 运行失败。
        Cancelled //!< 响应取消。
    };
    /**
     * @enum RunEventKind
     * @brief 事件的逻辑类型，包括阶段更新、求解复核及结果发布。
     */
    enum class RunEventKind {
        Stage, //!< 运行阶段变化。
        Metadata, //!< 已获知算例元数据。
        StepStarted, //!< 时间步开始。
        SolveAccepted, //!< 求解结果通过复核。
        StepCommitted, //!< 已接受的结果已发布，包括稳态结果。
        Message, //!< 运行消息。
        Finished //!< 运行结束。
    };

    /**
     * @struct emberfield::problem::CaseSummary
     * @brief 借用算例标识文本并保存运行展示所需的数值摘要。
     *
     * @details 字符串视图的有效期由发布者控制。需要跨回调保存时，复制为自有字符串。
     */
    struct CaseSummary {
        std::string_view name_, //!< 借用的算例名称。
            mesh_, //!< 借用的网格路径。
            analysis_, //!< 借用的分析类型名称。
            solver_; //!< 借用的线性求解方法名称。
        std::size_t nodes_{}, //!< 网格节点数。
            cells_{}, //!< 活动单元数。
            dofs_{}, //!< 温度自由度数。
            nonZeros_{}; //!< 已组装系统的 CSR 存储项数。
        double relativeTolerance_{}, //!< 线性求解的相对容差。
            absoluteTolerance_{}; //!< 线性求解的绝对容差。
    };

    /**
     * @struct emberfield::problem::RunEvent
     * @brief 保存一次同步运行事件的类型、阶段和可选数据。
     *
     * @details 先依据 kind_ 选择需要读取的字段。Metadata 提供摘要，Message 提供文本，
     * Finished 提供退出码。时间步事件可附带计划计数、时刻、实际步长和接受残差。
     * 事件及其借用字符串供同步回调读取，跨回调使用时须复制。
     */
    struct RunEvent {
        RunEventKind kind_{RunEventKind::Stage}; //!< 当前事件类型。
        RunStage stage_{RunStage::Loading}; //!< 当前阶段。
        std::string_view message_; //!< 临时文本，呈现端立即复制且清理控制字符。
        bool error_{}; //!< 消息是否发往标准错误；仅Message有效。
        std::optional<CaseSummary> summary_; //!< 仅Metadata有值。
        std::size_t step_{}, //!< 时间步相关事件的计数。稳态提交事件使用 1。
            totalSteps_{}; //!< 预检得到的计划步数。
        std::optional<double> time_, //!< 可用时为当前物理时刻。
            dt_, //!< 可用时为当前实际步长。
            acceptedResidual_; //!< 可用时为投影后的真实残差。
        double elapsedS_{}; //!< 运行墙钟秒数。
        int exitCode_{}; //!< 仅Finished有效，退出码与runCase一致。
    };

    /**
     * @class emberfield::problem::RunObserver
     * @brief 统一接收运行事件、批次进度和线性求解迭代信息。
     *
     * @details onEvent 传送阶段、元数据、候选步及运行结果。继承的 onProgress 传送组装工作段的计数，
     * onIteration 传送求解器迭代快照。三种回调由各自的生产路径同步调用，派生类可仅覆盖需要的入口。
     *
     * @par 事件时序
     * StepStarted 标记本次尝试开始。SolveAccepted 表示数值结果通过复核。
     * StepCommitted 在结果发布后通知，瞬态推进的已接受步从 1 开始，稳态发布时也会发出该事件。
     * Finished 传递运行退出码。事件包含的字符串可能借用发布者存储。
     *
     * @par 生命周期与取消
     * 运行入口借用观察者，观察者和它引用的状态应覆盖整个运行。
     * 覆盖函数须满足 noexcept，跨回调保存数据时按值复制，跨线程访问派生状态时自行同步。
     * 回调期间应避免重入运行入口。取消通过 RunControl 传递，由运行方在安全边界处理。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Frontend/Run.cuh，input 和 output 是本次运行的路径。
     * struct Observer : emberfield::problem::RunObserver {
     *     std::optional<int> exitCode;
     *
     *     void onEvent(const emberfield::problem::RunEvent& event) noexcept override {
     *         if (event.kind_ == emberfield::problem::RunEventKind::Finished) {
     *             exitCode = event.exitCode_;
     *         }
     *     }
     * };
     * Observer observer;
     * emberfield::problem::RunControl control;
     * const int result = emberfield::problem::runCase(input, output, nullptr, {}, &observer, &control);
     * // 运行返回后可读取 result 和 observer.exitCode。
     * @endcode
     */
    class RunObserver : public IterationObserver<double>, public ProgressObserver {
    public:
        /*!
         * @brief 接收运行编排同步发布的事件。
         * @param[in] event 当前回调期间有效的事件，含可能借用的字符串。
         * @note 默认实现直接返回。覆盖实现须满足 noexcept 并遵守 RunObserver 的生命周期约定。
         */
        virtual void onEvent(const RunEvent& event) noexcept { (void)event; }
    };
} // namespace emberfield::problem
