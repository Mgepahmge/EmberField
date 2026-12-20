/**
 * @file src/Frontend/CLI/Console.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现普通命令行显示的观察和输出接口。
 *
 * @details 普通控制台将运行阶段和求解反馈映射到文本输出。运行会话和结果发布通过共享 Frontend 入口执行。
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
