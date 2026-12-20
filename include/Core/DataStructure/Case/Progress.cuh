/**
 * @file include/Core/DataStructure/Case/Progress.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义内存算例进度事件的阶段与计数。
 *
 * @details 工作类型区分准备、组装及输出等进度来源。事件及总量约定用于观察者与上层 UI 之间传递已完成量和可知的范围。
 */
#pragma once
#include <cstddef>

/**
 * @brief 提供算例运行与进度所需的值类型及观察接口。
 */
namespace emberfield::problem {
    /**
     * @enum ProgressWork
     * @brief 每条计数是一个独立工作段，不混用不同循环的分母。
     */
    enum class ProgressWork {
        Cells, //!< 体单元组装。
        Boundaries, //!< 边界单元组装。
        VolumeLoad, //!< 体热源贡献。
        Flux, //!< 边界热流贡献。
        Convection //!< 边界对流贡献。
    };

    /**
     * @struct emberfield::problem::ProgressInfo
     * @brief 保存一个组装工作段的进度计数。
     *
     * @details determinate_ 为真时，completed_ 和 total_ 属于同一工作段。
     * 为假时呈现端应按不确定进度处理。不同工作段的计数各自独立。
     */
    struct ProgressInfo {
        ProgressWork work_{ProgressWork::Cells}; //!< 当前工作类别。
        std::size_t completed_{}; //!< 已完成实体数。
        std::size_t total_{}; //!< 本段实体总数；零表示空段。
        bool determinate_{true}; //!< 是否已知分母。
    };

    /**
     * @class emberfield::problem::ProgressObserver
     * @brief 同步接收批量组装和热载荷准备的进度事件。
     *
     * @details 调用者借用观察者并在提交进度的线程内调用 onProgress。
     * 事件反映当前工作段，例如单元组装、自然边界或体源贡献，生产者可先发送零进度，
     * 再在完成各批后更新。determinate_ 为假时可呈现活动状态。
     * 派生类覆盖回调以读取事件，默认实现直接返回。回调须为 noexcept，
     * 持久化进度时应复制所需字段，观察者实例须活到本次调用结束。
     *
     * @par 使用示例
     * @code{.cpp}
     * // 包含 Backend/Case/Assembly.cuh，plan 是已准备的热组装计划。
     * struct BatchObserver : emberfield::problem::ProgressObserver {
     *     std::optional<emberfield::problem::ProgressInfo> last;
     *
     *     void onProgress(const emberfield::problem::ProgressInfo& info) noexcept override {
     *         last = info;
     *     }
     * };
     * BatchObserver observer;
     * const auto model = emberfield::problem::assembleThermalModel(plan, &observer);
     * // observer.last 有值时保存最后一次进度快照。
     * @endcode
     */
    class ProgressObserver {
    public:
        virtual ~ProgressObserver() = default; //!< 多态释放。

        /*!
         * @brief 接收一个工作段的同步进度快照。
         * @param[in] info 本次回调期间有效的进度信息。需保留时按值复制。
         * @note 默认实现直接返回。覆盖实现须满足 noexcept。
         */
        virtual void onProgress(const ProgressInfo& info) noexcept { (void)info; }
    };
} // namespace emberfield::problem
