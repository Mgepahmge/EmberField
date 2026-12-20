// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Mingyu Wang, Ankang Xie, Song Wang, Chen Wang
/**
 * @file include/Core/DataStructure/Instrumentation/NVTXProfiler.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 NVTX 线程栈范围及可按构建配置启停的作用域宏。
 *
 * @details 改编自 T-BLAEQ 的 NVTXProfiler，保留颜色与可选调用编号。原许可证见 third-party/NVTXProfiler/LICENSE。
 * 启用 EMBERFIELD_ENABLE_NVTX 时提供 RAII 对象与标签宏。关闭时仅提供空宏，宏参数不求值。
 */
#pragma once

#if defined(EMBERFIELD_ENABLE_NVTX)
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <string>
#include <unordered_map>

/**
 * @brief 跨模块的性能分析范围工具。
 */
namespace emberfield {
    /**
     * @enum NvtxColor
     * @brief 标准ARGB颜色，alpha通道固定为不透明。
     */
    enum class NvtxColor : std::uint32_t {
        Red = 0xFFFF0000, //!< 红色。
        Green = 0xFF00FF00, //!< 绿色。
        Blue = 0xFF0000FF, //!< 蓝色。
        Cyan = 0xFF00FFFF, //!< 青色。
        Magenta = 0xFFFF00FF, //!< 品红。
        Yellow = 0xFFFFFF00, //!< 黄色。
        Orange = 0xFFFF8000, //!< 橙色。
        Purple = 0xFF8000FF, //!< 紫色。
        SpringGreen = 0xFF00FF80, //!< 春绿色。
        LimeGreen = 0xFF80FF00, //!< 酸橙绿。
        Rose = 0xFFFF0080, //!< 玫红。
        SkyBlue = 0xFF0080FF //!< 天蓝。
    };

    /**
     * @class emberfield::NvtxProfiler
     * @brief 以对象生命周期管理当前线程的一次 NVTX 栈范围。
     *
     * @details 构造准备名称和颜色后压入范围。正常退出作用域和异常展开通过析构弹栈，
     * 也可调用 release() 提前结束。活动范围须在构造线程上按后进先出的顺序释放，
     * 期间应避免从其他代码路径弹出同一范围。因此对象禁止复制和移动。
     *
     * 默认直接提交名称，无需查询计数表或初始化随机源。启用编号时，每个线程按原始名称分别计数，
     * 从第二次开始拼接反映调用次数的后缀，计数在 std::uint64_t 的最大值饱和。拼接后的标签最多保留 255 字节。
     * 随机颜色模式按线程初始化随机数发生器，从预设调色板选择颜色。
     *
     * @par 观测范围
     * 该对象标记主机线程上的操作区间。异步 GPU 工作的执行时间通过分析工具的设备时间线查看，
     * 范围构造和释放均无 CUDA 同步。
     *
     * @par 使用示例
     * 以下示例使用启用 NVTX 时提供的类型，并演示嵌套与提前释放。
     * @code{.cpp}
     * using emberfield::NvtxColor;
     * using emberfield::NvtxProfiler;
     *
     * NvtxProfiler step("thermal-step");
     * {
     *     NvtxProfiler assembly("assembly", NvtxProfiler::ColorMode::Fixed,
     *                           static_cast<std::uint32_t>(NvtxColor::Green));
     *     // 在此提交组装操作。离开内层后，先弹出 assembly。
     * }
     * step.release();
     * @endcode
     */
    class NvtxProfiler {
    public:
        /**
         * @enum ColorMode
         * @brief 无显式颜色、固定颜色或随机调色板。
         */
        enum class ColorMode {
            None, //!< 使用默认颜色。
            Fixed, //!< 使用固定颜色。
            Random //!< 选择生成的颜色。
        };

        /*!
         * @brief 为当前线程压入一个命名范围。
         *
         * @details 按配置更新线程局部名称计数，准备标签与颜色属性，最后将范围提交给 NVTX。
         * 任何发生于属性准备阶段的异常都会在压栈前传播。
         *
         * @param[in] name 指向以 NUL 结尾的有效标签字符串，存储须在本次调用期间有效。
         * @param[in] colorMode 颜色策略，默认使用 NVTX 的默认颜色。
         * @param[in] fixedColor ARGB 整数，仅在 Fixed 模式使用。
         * @param[in] countCalls 是否按线程与名称添加调用编号，默认为 false。
         * @pre colorMode 为合法枚举值。
         * @throws std::bad_alloc 启用编号时，计数表或名称分配失败。
         * @throws std::runtime_error 随机颜色首次初始化时，系统随机源失败。
         */
        explicit NvtxProfiler(const char* name, ColorMode colorMode = ColorMode::None,
                              std::uint32_t fixedColor = 0xFFFFFFFF, bool countCalls = false) {
            char numbered[256];
            if (countCalls) {
                auto& count = counters()[name];
                if (count != std::numeric_limits<std::uint64_t>::max()) {
                    ++count;
                }
                if (count > 1) {
                    std::snprintf(numbered, sizeof(numbered), "%s#%llu", name, static_cast<unsigned long long>(count));
                    name = numbered;
                }
            }
            nvtxEventAttributes_t attributes{};
            attributes.version = NVTX_VERSION;
            attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
            attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
            attributes.message.ascii = name;
            if (colorMode != ColorMode::None) {
                attributes.colorType = NVTX_COLOR_ARGB;
                attributes.color = colorMode == ColorMode::Random ? randomColor() : fixedColor;
            }
            nvtxRangePushEx(&attributes);
            active_ = true;
        }

        NvtxProfiler(const NvtxProfiler&) = delete; //!< 栈范围不可复制。
        NvtxProfiler& operator=(const NvtxProfiler&) = delete; //!< 栈范围不可复制赋值。
        NvtxProfiler(NvtxProfiler&&) = delete; //!< 禁止改变栈范围的生命周期顺序。
        NvtxProfiler& operator=(NvtxProfiler&&) = delete; //!< 禁止移动赋值。

        /*!
         * @brief 析构时结束仍活动的范围。
         * @pre 若范围活动，须在构造线程且位于范围栈顶。
         */
        ~NvtxProfiler() noexcept { release(); }

        /*!
         * @brief 提前弹出本对象对应的范围。
         * @details 首次弹出后清除活动标记，后续释放直接返回。
         * @pre 若范围活动，须在构造线程且位于范围栈顶。
         */
        void release() noexcept {
            if (active_) {
                nvtxRangePop();
                active_ = false;
            }
        }

        /*!
         * @brief 查询本对象记录的活动状态。
         * @return 对象仍有待弹出的范围时为 true。
         */
        bool isActive() const noexcept { return active_; }

    private:
        /*!
         * @brief 访问当前线程的标签计数表。
         * @return 以原始标签字符串为键的可写映射。
         */
        static std::unordered_map<std::string, std::uint64_t>& counters() {
            thread_local std::unordered_map<std::string, std::uint64_t> values;
            return values;
        }

        /*!
         * @brief 从调色板均匀选取一种颜色。
         * @return ARGB 颜色值。
         * @throws std::runtime_error 线程首次初始化随机源失败。
         */
        static std::uint32_t randomColor() {
            thread_local std::mt19937 generator(std::random_device{}());
            thread_local std::uniform_int_distribution<std::size_t> distribution(0, palette_.size() - 1);
            return palette_[distribution(generator)];
        }

        bool active_{}; //!< 本对象是否尚未结束范围。
        static constexpr std::array<std::uint32_t, 12> palette_{
            static_cast<std::uint32_t>(NvtxColor::Red),
            static_cast<std::uint32_t>(NvtxColor::Green),
            static_cast<std::uint32_t>(NvtxColor::Blue),
            static_cast<std::uint32_t>(NvtxColor::Cyan),
            static_cast<std::uint32_t>(NvtxColor::Magenta),
            static_cast<std::uint32_t>(NvtxColor::Yellow),
            static_cast<std::uint32_t>(NvtxColor::Orange),
            static_cast<std::uint32_t>(NvtxColor::Purple),
            static_cast<std::uint32_t>(NvtxColor::SpringGreen),
            static_cast<std::uint32_t>(NvtxColor::LimeGreen),
            static_cast<std::uint32_t>(NvtxColor::Rose),
            static_cast<std::uint32_t>(NvtxColor::SkyBlue)}; //!< 标准ARGB调色板。
    };
} // namespace emberfield

/// @cond INTERNAL
#define EMBERFIELD_NVTX_JOIN_IMPL(left, right) left##right
#define EMBERFIELD_NVTX_JOIN(left, right) EMBERFIELD_NVTX_JOIN_IMPL(left, right)
/// @endcond
/*!
 * @brief 在当前块声明一个默认颜色的范围。
 * @details 启用时声明具有独立名称的局部对象，在其作用域结束时弹栈。禁用时展开为空。
 * @param[in] name 指向以 NUL 结尾的标签字符串。
 *
 * @par 使用示例
 * 此写法适用于启用和禁用两种构建。
 * @code{.cpp}
 * {
 *     EMBERFIELD_NVTX_SCOPE("assembly");
 *     {
 *         EMBERFIELD_NVTX_SCOPE_COLOR("scatter", emberfield::NvtxColor::SkyBlue);
 *         // 在此提交散布操作。
 *     }
 *     {
 *         EMBERFIELD_NVTX_SCOPE_RANDOM("finalize");
 *         // 在此提交收尾操作。
 *     }
 * }
 * @endcode
 */
#define EMBERFIELD_NVTX_SCOPE(name)                                                                                    \
    [[maybe_unused]] ::emberfield::NvtxProfiler EMBERFIELD_NVTX_JOIN(emberfieldNvtxRange_, __COUNTER__)(name)
/*!
 * @brief 在当前块声明一个固定颜色的范围。
 * @details 启用时声明具有独立名称的局部对象，在其作用域结束时弹栈。禁用时展开为空。
 * @param[in] name 指向以 NUL 结尾的标签字符串。
 * @param[in] color 可转换为 std::uint32_t 的 ARGB 值，例如 NvtxColor 的枚举值。
 */
#define EMBERFIELD_NVTX_SCOPE_COLOR(name, color)                                                                       \
    [[maybe_unused]] ::emberfield::NvtxProfiler EMBERFIELD_NVTX_JOIN(emberfieldNvtxRange_, __COUNTER__)(               \
        name, ::emberfield::NvtxProfiler::ColorMode::Fixed, static_cast<std::uint32_t>(color))
/*!
 * @brief 在当前块声明一个随机调色板颜色的范围。
 * @details 启用时声明具有独立名称的局部对象，在其作用域结束时弹栈。禁用时展开为空。
 * @param[in] name 指向以 NUL 结尾的标签字符串。
 */
#define EMBERFIELD_NVTX_SCOPE_RANDOM(name)                                                                             \
    [[maybe_unused]] ::emberfield::NvtxProfiler EMBERFIELD_NVTX_JOIN(emberfieldNvtxRange_, __COUNTER__)(               \
        name, ::emberfield::NvtxProfiler::ColorMode::Random)
#else
#define EMBERFIELD_NVTX_SCOPE(name)
#define EMBERFIELD_NVTX_SCOPE_COLOR(name, color)
#define EMBERFIELD_NVTX_SCOPE_RANDOM(name)
#endif
