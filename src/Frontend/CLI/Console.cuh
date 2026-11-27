/**
 * @file src/Frontend/CLI/Console.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 普通终端消息接收端，无ANSI控制序列。
 *
 * @details 处理命令行流程及用户可见状态。
 */
#pragma once
#include <Core/DataStructure/Case/RunObserver.cuh>
/**
 * @brief EmberField终端观察与进度接口，不持有数值资源。 */
namespace emberfield::cli {
    /**
     * @class emberfield::cli::ConsolePresenter
     * @brief 保持普通模式逐行输出，不逐次打印迭代。
     * @code
     * ConsolePresenter presenter;
     * @endcode
     */
    class ConsolePresenter final : public problem::RunObserver {
    public:
        /*!
         * @brief 输出文本消息，捕获流异常。
         * @param[in] event 临时事件。
         * @pre 串行调用。
         * @note 无返回值。
         * @code
         * presenter.onEvent(event);
         * @endcode
         */
        void onEvent(const problem::RunEvent& event) noexcept override;
    };
} // namespace emberfield::cli
