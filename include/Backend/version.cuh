/**
 * @file include/Backend/version.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 声明 EmberField 的版本查询。
 *
 * @details 版本对象保存主、次和修订号，查询返回库构建配置给出的值。CLI、日志和结果元数据可通过同一 API 获取版本。
 *
 * 该接口与算例内容、CUDA 设备及求解配置无关，可以在加载网格或创建执行资源之前调用。
 */
#pragma once

/**
 * @brief 提供热传导有限元求解器的公共接口及其基础数据类型。
 */
namespace emberfield {

    /**
     * @struct emberfield::Version
     * @brief 保存语义化版本号的主版本、次版本和修订版本。
     *
     * 此类型仅持有整数值，无需管理外部资源。
     * @code{.cpp}
     * const auto currentVersion = emberfield::version();
     * const int majorVersion = currentVersion.major_;
     * @endcode
     */
    struct Version {
        int major_{}; //!< 主版本号，表示不兼容的接口变更。
        int minor_{}; //!< 次版本号，表示向后兼容的功能扩展。
        int patch_{}; //!< 修订版本号，表示向后兼容的问题修复。
    };

    /**
     * @brief 查询当前链接的 EmberField 库版本。
     * @details 无参数，不抛出异常。
     * @pre 无额外约束，不要求初始化 CUDA 设备。
     * @return 包含主版本号、次版本号和修订版本号的版本对象。
     * @code{.cpp}
     * const auto currentVersion = emberfield::version();
     * const int minorVersion = currentVersion.minor_;
     * @endcode
     */
    [[nodiscard]] Version version() noexcept;

} // namespace emberfield
