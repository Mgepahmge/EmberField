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
 * @brief EmberField终端观察与进度接口，不持有数值资源。 */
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
     * @brief 已完成批的有界计数。
     * @code
     * ProgressInfo p;
     * @endcode
     */
    struct ProgressInfo {
        ProgressWork work_{ProgressWork::Cells}; //!< 当前工作类别。
        std::size_t completed_{}; //!< 已完成实体数。
        std::size_t total_{}; //!< 本段实体总数；零表示空段。
        bool determinate_{true}; //!< 是否已知分母。
    };
    /**
     * @class emberfield::problem::ProgressObserver
     * @brief 同步观察批边界，借用期内须有效。
     * @par 使用示例
     * @code{.cpp}
     * // plan 是已准备并可组装的热模型计划。
     * struct BatchObserver : emberfield::problem::ProgressObserver {
     *     std::size_t completed{};
     *     void onProgress(const emberfield::problem::ProgressInfo& info) noexcept override {
     *         completed = info.completed_;
     *     }
     * } observer;
     * const auto model = emberfield::problem::assembleThermalModel(plan, &observer);
     * @endcode
     */
    class ProgressObserver {
    public:
        virtual ~ProgressObserver() = default; //!< 多态释放。
        /*!
         * @brief 接收已有计数。
         * @param[in] info 本段快照。
         * @pre 不抛异常或保留引用。
         * @note 无返回值。
         * @code
         * observer.onProgress(info);
         * @endcode
         */
        virtual void onProgress(const ProgressInfo& info) noexcept { (void)info; }
    };
} // namespace emberfield::problem
