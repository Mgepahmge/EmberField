# 第三方组件

本目录记录 EmberField 随源码分发的第三方依赖和改编组件。各组件保留原版权及许可证声明。每个条目依次填写**项目与用途、来源与版本、源码与接入、本地变更、许可证、安装产物、完整性记录**。安装路径以 CMake 的 `${CMAKE_INSTALL_DATADIR}` 为基准，通常为 `share`。

## CLI11

| 字段 | 说明 |
| --- | --- |
| 项目与用途 | C++ 命令行解析库，用于 EmberField CLI 的选项和参数解析。[上游项目](https://github.com/CLIUtils/CLI11) |
| 来源与版本 | 经项目所有者授权，从 T-BLAEQ 的 `src/CLI11.hpp` 和 `THIRD_PARTY_LICENSES/CLI11LICENSE` 复制。收录头文件声明版本为 **2.6.1**。 |
| 源码与接入 | 单头文件，由 `emberfield_cli` 私有引入。入口位于 `src/Frontend/CLI/Main.cu`。[CLI11.hpp](CLI11/CLI11.hpp) |
| 本地变更 | 按原样收录头文件和许可证，保留两处各自的版权年份。 |
| 许可证 | BSD-3-Clause。[许可证原文](CLI11/LICENSE) |
| 安装产物 | 头文件安装到 `${CMAKE_INSTALL_DATADIR}/EmberField/third-party/CLI11/`。许可证安装到 `${CMAKE_INSTALL_DATADIR}/licenses/EmberField/CLI11/`。 |
| 完整性记录 | 仓库 `CLI11.hpp` 的 SHA256 为 `8bad421104bbac1d763be60e3f833768e72c2d9f6fa14a6d19162979ba97c2e9`。仓库 `LICENSE` 的 SHA256 为 `79befe5e6cfba74faaf147acb32c645e65cb03664c6a7c7ddb9fef2ec937ed9f`。 |

## FTXUI

| 字段 | 说明 |
| --- | --- |
| 项目与用途 | 终端交互界面库，用于 EmberField CLI 的 TUI 布局、事件处理和进度显示。[上游项目](https://github.com/ArthurSonzogni/FTXUI) |
| 来源与版本 | 来自项目所有者提供的 `EmberField-TUI-demo.zip`，归档内目录为 `EmberField-TUI-demo/vendor/ftxui/`。**6.1.9** 为收录副本的 CMake 版本声明，上游发布版本尚未独立核验。 |
| 源码与接入 | `EMBERFIELD_BUILD_TUI=ON` 时，从收录源码构建并将 `ftxui::component` 私有链接至 `emberfield_cli`。TUI 需要 POSIX。Windows 使用默认的 `OFF` 构建普通 CLI。[构建定义](ftxui/CMakeLists.txt) |
| 本地变更 | 收录文件与 demo 归档副本一致。EmberField 的 CMake 配置关闭 FTXUI 自己的示例、测试、模糊测试、文档及安装规则。 |
| 许可证 | MIT。[许可证原文](ftxui/LICENSE) |
| 安装产物 | 启用 TUI 时，许可证安装到 `${CMAKE_INSTALL_DATADIR}/licenses/EmberField/ftxui/`。 |
| 完整性记录 | 原 demo ZIP 的 SHA256 为 `ef43f201559cba08d180d1b1ade1f34c3b489bf5a10dd67f1d682d3930da6c0a`。仓库 `LICENSE` 的 SHA256 为 `0224d97639ad37047d719a5ed5c0acc98de1c58ae63be0c27183dcad1328fc61`。 |

## NVTXProfiler

| 字段 | 说明 |
| --- | --- |
| 项目与用途 | 改编自 T-BLAEQ 的 RAII 性能分析标记封装，用于记录 EmberField 的 NVTX 作用域。 |
| 来源与版本 | 原实现为 T-BLAEQ 的 `src/utils/NVTXProfiler.cuh`，来源修订为 `1a54d5d3837c677ba2bef9d991fc40c93cc63836`。 |
| 源码与接入 | 适配头文件位于 `include/Core/DataStructure/Instrumentation/NVTXProfiler.cuh`。通过 `EMBERFIELD_ENABLE_NVTX=ON` 启用，使用 CUDA Toolkit 提供的 `nvtx3/nvToolsExt.h`，默认关闭。[适配头文件](../include/Core/DataStructure/Instrumentation/NVTXProfiler.cuh) |
| 本地变更 | 调整项目命名空间与文档，增加编译开关和作用域宏，默认使用固定名称，可选线程局部调用编号。保留 ARGB 配色约定，作用域对象禁止复制和移动。[修改声明](NVTXProfiler/NOTICE) |
| 许可证 | Apache-2.0。[许可证原文](NVTXProfiler/LICENSE) · [NOTICE](NVTXProfiler/NOTICE) |
| 安装产物 | `LICENSE` 和 `NOTICE` 安装到 `${CMAKE_INSTALL_DATADIR}/licenses/EmberField/NVTXProfiler/`。 |
| 完整性记录 | 原 README 登记的来源头文件 SHA256 为 `8f2edaa7236ef9e542446a7b950baedde909d9524ec2984c5bed3d5870fe27e1`，来源许可证 SHA256 为 `ebde68e358a77e10df42a65e1a0c61f7ea1042f2447b9d4d75a168fd78a467b4`。当前仓库 `LICENSE` 的 SHA256 为 `89aa607b81d3963a7933c36070f11104ca551836cb114390bf714ccbfd70385b`。 |

## PEGTL

| 字段 | 说明 |
| --- | --- |
| 项目与用途 | C++ 解析表达式文法库，用于 Core 的标量表达式解析。[上游项目](https://github.com/taocpp/PEGTL) |
| 来源与版本 | 收录上游 **3.2.8** 发布归档的 `include/` 和 `LICENSE`。[发布归档](https://codeload.github.com/taocpp/PEGTL/zip/refs/tags/3.2.8) |
| 源码与接入 | 头文件由 `emberfield_core` 私有引入。解析在主机执行，CPU 和 CUDA 求值均使用 EmberField 自身的指令表示。[头文件目录](PEGTL/include) |
| 本地变更 | 按原样收录头文件与许可证。 |
| 许可证 | MIT，保留 Dr. Colin Hirsch 和 Daniel Frey 的原始版权声明。[许可证原文](PEGTL/LICENSE) |
| 安装产物 | 许可证安装到 `${CMAKE_INSTALL_DATADIR}/licenses/EmberField/PEGTL/`。公开 API 头文件无需 PEGTL。 |
| 完整性记录 | 上游 ZIP 的 SHA256 为 `064f230cc12029802013fde046f754be956f589bcc2206fd70a31aea5df22b3b`。 |

## picojson

| 字段 | 说明 |
| --- | --- |
| 项目与用途 | C++ 单头文件 JSON 库，用于 Frontend 的算例与资源限额解析、算例序列化和结果元数据读写。[上游项目](https://github.com/kazuho/picojson) |
| 来源与版本 | 经项目所有者授权，从 T-BLAEQ 的 `src/picojson.h` 及其 `THIRD_PARTY_LICENSES/picojsonLICENSE.` 复制。收录副本的精确发布版本尚未确认。 |
| 源码与接入 | 头文件由 `emberfield_frontend` 私有引入。算例和限额读取由 `src/Frontend/IO/Case/Case.cu` 适配，相关 IO 源文件启用 `PICOJSON_USE_INT64`。[picojson.h](picojson/picojson.h) |
| 本地变更 | 按原样收录源码，沿用原库的区域设置适配。EmberField 在 IO 层检查点号小数语法、UTF-8 和重复键，限制递归与值数量，并预检整数词法范围，避免超出 `int64` 的整数退回双精度表示而丢失精度。 |
| 许可证 | BSD-2-Clause。[许可证原文](picojson/LICENSE) |
| 安装产物 | 头文件安装到 `${CMAKE_INSTALL_DATADIR}/EmberField/third-party/picojson/`。许可证安装到 `${CMAKE_INSTALL_DATADIR}/licenses/EmberField/picojson/`。 |
| 完整性记录 | 仓库 `picojson.h` 的 SHA256 为 `5ddf7276d04926da7be243e7af49258e78cc27278ee9097ba45b942c7a6b5f9d`。仓库 `LICENSE` 的 SHA256 为 `5585fe141cc7bb08c953f3859db608852968d0bbc625b9b6d95c0bd6349bacb6`。 |

仓库文件的 SHA256 按 Git 中保存的字节计算。原归档的 SHA256 按归档文件字节计算。
