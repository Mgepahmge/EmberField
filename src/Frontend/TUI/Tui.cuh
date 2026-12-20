/**
 * @file src/Frontend/TUI/Tui.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 声明交互式终端运行入口。
 *
 * @details 终端界面借助共享算例运行流程取得工作阶段与迭代进度。平台支持及普通控制台回退由前端启动路径决定。
 */
#pragma once
#include <Frontend/Run.cuh>
#include <string>

/**
 * @brief EmberField终端观察与进度接口，不持有数值资源。 */
namespace emberfield::cli {
    /**
     * @struct emberfield::cli::TerminalCapabilities
     * @brief 本次终端可用性。
     * @code
     * TerminalCapabilities caps;
     * @endcode
     */
    struct TerminalCapabilities {
        bool interactive_{}; //!< POSIX输入输出均TTY且TERM可用；Windows后端固定false。
        int columns_{}, //!< 当前终端列数，未知时为零。
            rows_{}; //!< 当前终端行数，未知时为零。
    };
    /**
     * @enum UiMode
     * @brief 解析后的呈现选择。
     */
    enum class UiMode {
        Plain, //!< 普通文本呈现。
        Tui //!< 全屏终端界面。
    };
    /**
     * @brief 查询终端，无参数无额外前提。
     * @return POSIX的TTY与当前尺寸；Windows返回默认不可用快照，不初始化CUDA。
     * @code
     * auto caps=terminalCapabilities();
     * @endcode
     */
    TerminalCapabilities terminalCapabilities() noexcept;
    /*!
     * @brief 选择呈现模式。
     * @param[in] requested auto/tui/plain。
     * @param[in] capabilities 当前终端。
     * @pre 无。
     * @return 实际模式；显式不可用tui抛runtime_error。
     * @code
     * auto mode=selectUiMode("auto",terminalCapabilities());
     * @endcode
     */
    UiMode selectUiMode(const std::string& requested, TerminalCapabilities capabilities);
    /*!
     * @brief 主线程展示并等待唯一计算线程，始终join后返回。
     * @param[in] input 算例。
     * @param[out] output 结果目录。
     * @param[in] limits 资源限制。
     * @param[in] noWait 完成后立即退出。
     * @pre TUI构建且终端可用。
     * @return runCase退出码，异常在恢复终端并join后传播。
     * @code
     * auto code=runTui(input,output,limits,true);
     * @endcode
     */
    int runTui(const std::filesystem::path& input, const std::filesystem::path& output,
               const problem::ResourceLimits& limits, bool noWait);
} // namespace emberfield::cli
