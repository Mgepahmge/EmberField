/**
 * @file src/Frontend/CLI/Console.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 普通文本呈现实现。
 *
 * @details 处理命令行流程及用户可见状态。
 */

/**
 * @namespace emberfield::cli
 * @brief EmberField终端观察与进度接口，不持有数值资源。
 */

#include <iostream>
#include "Console.cuh"

namespace emberfield::cli {
    void ConsolePresenter::onEvent(const problem::RunEvent& event) noexcept {
        if (event.kind_ != problem::RunEventKind::Message) {
            return;
        }
        try {
            (event.error_ ? std::cerr : std::cout) << event.message_ << std::flush;
        }
        catch (...) {
        }
    }
} // namespace emberfield::cli
