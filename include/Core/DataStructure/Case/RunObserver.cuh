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
 * @brief EmberField终端观察与进度接口，不持有数值资源。 */
namespace emberfield::problem {
    /**
     * @class emberfield::problem::RunControl
     * @brief 原子取消请求，仅在运行编排安全边界消费。
     * @code
     * RunControl control; control.requestCancel();
     * @endcode
     */
    class RunControl {
    public:
        /*!
         * @brief 请求取消，无参数无前提。
         * @note 无返回，不中断CUDA操作。
         * @code
         * control.requestCancel();
         * @endcode
         */
        void requestCancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
        /*!
         * @brief 查询请求，无参数无前提。
         * @return 是否取消。
         * @code
         * bool c=control.cancelled();
         * @endcode
         */
        bool cancelled() const noexcept { return cancelled_.load(std::memory_order_relaxed); }

    private:
        std::atomic<bool> cancelled_{false}; //!< 可跨线程请求；不与信号处理器共享。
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
     * @brief 事件含义，StepCommitted仅表示已发布且已接受的实际时间步。
     */
    enum class RunEventKind {
        Stage, //!< 运行阶段变化。
        Metadata, //!< 已获知算例元数据。
        StepStarted, //!< 时间步开始。
        SolveAccepted, //!< 求解结果通过复核。
        StepCommitted, //!< 当前候选步已提交。
        Message, //!< 运行消息。
        Finished //!< 运行结束。
    };
    /**
     * @struct emberfield::problem::CaseSummary
     * @brief 展示所需标量及借用字符串，回调返回后不可保留引用。
     * @code
     * CaseSummary summary;
     * @endcode
     */
    struct CaseSummary {
        std::string_view name_, //!< 借用的算例名称。
            mesh_, //!< 借用的网格路径。
            analysis_, //!< 借用的分析类型名称。
            solver_; //!< 借用的线性求解方法名称。
        std::size_t nodes_{}, //!< 网格节点数。
            cells_{}, //!< 活动单元数。
            dofs_{}, //!< 温度自由度数。
            nonZeros_{}; //!< 已组装系统的非零项数。
        double relativeTolerance_{}, //!< 线性求解的相对容差。
            absoluteTolerance_{}; //!< 线性求解的绝对容差。
    };
    /**
     * @struct emberfield::problem::RunEvent
     * @brief 同步事件视图，不拥有数值资源。
     * @code
     * RunEvent event;
     * @endcode
     */
    struct RunEvent {
        RunEventKind kind_{RunEventKind::Stage}; //!< 当前事件类型。
        RunStage stage_{RunStage::Loading}; //!< 当前阶段。
        std::string_view message_; //!< 临时文本，呈现端立即复制且清理控制字符。
        bool error_{}; //!< 消息是否发往标准错误；仅Message有效。
        std::optional<CaseSummary> summary_; //!< 仅Metadata有值。
        std::size_t step_{}, //!< 实际步号，初态为零。
            totalSteps_{}; //!< 预检得到的计划步数。
        std::optional<double> time_, //!< 可用时为当前物理时刻。
            dt_, //!< 可用时为当前实际步长。
            acceptedResidual_; //!< 可用时为投影后的真实残差。
        double elapsedS_{}; //!< 运行墙钟秒数。
        int exitCode_{}; //!< 仅Finished有效，退出码与runCase一致。
    };
    /**
     * @class emberfield::problem::RunObserver
     * @brief 可选运行观察者，所有回调同步、无异常且不可重入。
     *
     * @par 事件来源
     * 统一接收加载及运行阶段、批量组装进度和迭代标量。回调在调用线程中执行，内部保存数据时复制所需字段并独立同步。
     *
     * @par 生命周期
     * 运行入口只借用观察者。观察者及其引用的状态须覆盖本次运行，回调不得重入运行接口或向外抛异常。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Frontend/Run.cuh。input、output 和 limits 是本次运行的参数。
     * struct Observer : emberfield::problem::RunObserver {
     *     emberfield::problem::RunStage lastStage{};
     *
     *     void onEvent(const emberfield::problem::RunEvent& event) noexcept override {
     *         lastStage = event.stage_;
     *     }
     * } observer;
     * const int code = emberfield::problem::runCase(input, output, nullptr, limits, &observer, nullptr);
     * // 运行返回后，可读取 observer 保存的阶段及退出码。
     * @endcode
     */
    class RunObserver : public IterationObserver<double>, public ProgressObserver {
    public:
        /*!
         * @brief 接收运行事件。
         * @param[in] event 临时视图。
         * @pre 不保留引用或抛异常。
         * @note 无返回值。
         * @code
         * observer.onEvent(event);
         * @endcode
         */
        virtual void onEvent(const RunEvent& event) noexcept { (void)event; }
    };
} // namespace emberfield::problem
