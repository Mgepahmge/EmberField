# 架构与内存 API

## 选择集成入口

仅使用向量或网格等共享类型时，链接 `EmberField::core`。需要内存求解或算例会话时，链接 `EmberField::emberfield`。需要载入 JSON/MSH 或发布结果时，链接 `EmberField::frontend`。

嵌入内存接口时，将未提交候选作为暂态。求解器收敛、投影后的真实残差复核、结果消费成功依次成立后才提交。若消费端抛出异常，可以销毁会话并按需求重启，已提交的历史仍有独立含义。

正式源码分为 Core、Backend、Frontend，依赖方向为 Frontend → Backend → Core。
三个安装目标分别为 `EmberField::core`、`EmberField::emberfield` 和
`EmberField::frontend`。链接 Backend 可以使用纯内存网格、有限元、求解器和热算例；
文件加载与结果发布需要链接 Frontend。

| 目录 | 职责 |
| --- | --- |
| Core/DataStructure | 网格、CSR、数组、资源基础类型及借用视图 |
| Core/Kernel | 自写 CUDA kernel 和 device 函数 |
| Core/Operators | kernel 启动配置及 CUDA 数学库调用 |
| Core/Algorithms | Mesh、FEM、Solver、Thermal 的计算顺序与终止条件 |
| Backend | 可独立使用的 API，以及长期资源、计划和缓存的生命周期 |
| Frontend/IO、CLI、TUI | 文件格式、用户交互、进度呈现和结果发布 |

Core 内 Algorithms 调用 Operators，Operators 调用 Kernel，各层按需使用
DataStructure。Backend 不直接启动 kernel。`scripts/check_architecture.py`
检查项目 include、设备代码位置、启动位置、数学库调用位置和实际构建目标。
文本检查不能代替对所有权及生命周期的代码审查。

## 资源边界

算法借用输入、可写输出、执行计划和可复用工作区，不接管调用方资源。
算法可以在运行期间分配临时 RAII 资源，正常返回和异常退出时都应释放。
长期计划和跨调用缓存仍由 Backend 管理。固定规模的重复热路径优先复用工作区，
但“算法内零分配”不是分层规则，也不应为此增加无收益的接口复杂度。

例如 Backend 的 `Cg` 或 `BiCgStab` 拥有矩阵快照、预条件组件和工作向量；
`IterationContext::operations()` 提供借用原语，`SpmvPlan::view()` 提供借用
描述符和临时空间。Core 的 `cg`、`biCgStab` 显式呈现递推、残差刷新、退化检查和
终止前真实残差检查。视图不延长 owner 生命周期，同一可变计划不可并发执行。

## 纯内存热算例

`problem::CaseDefinition` 是物理定义，不包含输入路径、输出目录或文件编码。
坐标到米的换算由 `coordinateScale_` 表达。Frontend 的 `io::CaseDocument`
在它的基础上增加 `mesh_` 文件来源和 `publication_` 发布选项；JSON 协议仍使用
原有 mesh/output 字段。

```cpp
#include <Backend/Case/Session.cuh>
#include <cmath>

// definition 是已填写的物理定义，mesh 是共享且不再通过其他别名修改的网格。
auto prepared = emberfield::problem::prepareCase(definition, mesh);
if (!prepared.prepared_) {
    // 显示各阶段 diagnostics_；不访问半准备对象。
    return;
}
emberfield::problem::CaseSession session(prepared.prepared_);
session.assemble();
while (session.beginStep()) {
    session.buildSystem();
    session.setupSolve();
    const auto report = session.solve();
    if (report.status_ != emberfield::SolveStatus::Converged) return;
    const auto [residual, tolerance] = session.check();
    if (!std::isfinite(residual) || residual > tolerance) return;
    auto fields = session.fields(true);
    consume(fields); // 调用方消费者；失败时不提交。
    session.commitStep();
}
```

瞬态的 `nextStep()` 只查看下一候选区间，`commitStep()` 才替换历史温度和接受时刻。
状态顺序错误抛 `std::logic_error`；求解未收敛通过 `SolveResult` 返回，资源异常传播。
数值或消费者失败后可以销毁会话；接口不承诺任意失败后自动回滚并重试。
`fields(false)` 可以只请求诊断和监测，避免下载完整可视化场。

`SolveSession` 是较低层的固定配置求解资源对象，缓存键由调用方提供的矩阵修订和
精确实际步长决定；调用方必须保证两者唯一标识系统矩阵。它不验证调用方自行复用的
修订号是否仍对应同一矩阵。

## 文件与交互流程

CLI 与 TUI 共用 `Frontend/Run.cu`，顺序为加载、内存准备、组装、候选求解与复核、
后处理、发布和提交。Backend 的监测定位是类型化值；Frontend 将其转为 JSON。
`ArchiveMetadata` 拥有摘要数据并共享不可变网格，不长期持有求解或后处理计划。
取消在既有安全边界生效，不强行中断 CUDA 调用。

Windows 安装目标传播 UTF-8 头文件解析设置。CUDA 与 MSVC 工具链及主机编译器的
选择仍由消费工程负责；不要混用不同版本的编译器与标准库环境。
