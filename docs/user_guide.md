# EmberField 用户手册

## Backend API

在 CUDA/C++20 项目中使用已安装的 EmberField。将安装前缀加入 `CMAKE_PREFIX_PATH`，并为消费程序设置与设备匹配的 `CMAKE_CUDA_ARCHITECTURES`。

~~~cmake
cmake_minimum_required(VERSION 3.24)
project(HeatClient LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
find_package(EmberField 0.1 CONFIG REQUIRED)
add_executable(heat-client main.cu)
target_link_libraries(heat-client PRIVATE EmberField::emberfield)
~~~

Backend 接收内存中的网格、算例或矩阵。示例程序如需读取 JSON、MSH，或直接执行文件到结果目录的完整流程，可链接 `EmberField::frontend` 使用对应文件入口。

| 用途 | 主要 API | 公开头文件 |
| --- | --- | --- |
| 准备完整算例 | `problem::prepareCase(definition, mesh, limits)` 返回准备对象和按阶段排列的诊断。 | `Backend/Case/Session.cuh` |
| 分阶段检查输入 | `problem::bindCase` 将物理组绑定到网格。随后可调用 `problem::buildTemperatureSpace` 检查自由度，再调用 `problem::prepareThermalCase` 取得准备对象。 | `Backend/Case/Binding.cuh`、`TemperatureSpace.cuh`、`Preparation.cuh` |
| 在内存中运行热算例 | `problem::CaseSession` 按步求解并返回温度场、监测值和热量诊断。稳态处理一个候选，瞬态逐步提交。 | `Backend/Case/Session.cuh` |
| 单独取得常物性热模型或线性系统 | `problem::buildThermalAssemblyPlan`、`problem::assembleThermalModel`。稳态使用 `problem::buildThermalSteadySystem`。瞬态使用 `problem::ThermalTimeCursor` 取得候选步，通过 `problem::ThermalEvolutionContext::assemble` 组装末态，再将末态、前一步温度和快照传给 `problem::buildThermalStepSystem`。 | `Backend/Case/Assembly.cuh`、`System.cuh`、`Temporal.cuh` |
| 检查网格外侧 | `mesh::buildFacetTopology` 提供单元侧与相邻单元的关系。 | `Backend/Mesh/FacetTopology.cuh` |
| 求解已有矩阵 | `Pcg<T, I>`、`BiCgStab<T, I>` 或 `Richardson<T, I>`。先用 `setup(matrix)` 配置，再用 `apply(rhs, x)` 求解。检查返回状态后读取 `x`。 | `Backend/Solver/Iterative/Pcg.cuh`、`BiCgStab.cuh`、`Richardson.cuh` |
| 查询版本 | `version()` 返回库版本。 | `Backend/version.cuh` |

表中名称位于 `emberfield` 命名空间内。算例准备成功时 `prepared_` 非空。预期输入问题可从 `diagnostics_` 定位，各条诊断提供代码、字段路径与消息。资源或运行异常由调用方捕获。使用设备接口前应选择有效 CUDA 设备，同一会话的方法按顺序串行调用。

### 在内存中求解并取得结果

下面的函数可放入消费程序。查询 `session.needsPicard()` 后选择 `solveNonlinear()` 或 `solve()`，其余会话调用顺序相同。调用方提供算例定义和与其匹配的共享只读网格，回调接收当前步号及结果。稳态步号为 0。回调结束后才提交候选，回调异常会传给调用方，当前候选仍待提交。

~~~cpp
#include <Backend/Case/Session.cuh>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <memory>

int solveCaseInMemory(
    const emberfield::problem::CaseDefinition& definition,
    const std::shared_ptr<const emberfield::mesh::Mesh>& mesh,
    const std::function<void(std::size_t, const emberfield::problem::ThermalFields&)>& consume) {
    namespace problem = emberfield::problem;
    const auto preparation = problem::prepareCase(definition, mesh);
    for (const auto& stage : preparation.diagnostics_) {
        for (const auto& entry : stage.diagnostics_.entries()) {
            std::cerr << entry.code_ << " " << entry.path_ << " " << entry.message_ << '\n';
        }
    }
    if (!preparation.prepared_) {
        return 2;
    }

    problem::CaseSession session(preparation.prepared_);
    session.assemble();
    while (session.beginStep()) {
        session.buildSystem();
        session.setupSolve();
        if (session.needsPicard()) {
            const auto report = session.solveNonlinear();
            if (report.status_ != emberfield::thermal::PicardStatus::converged) {
                return 3;
            }
        } else {
            const auto report = session.solve();
            if (report.status_ != emberfield::SolveStatus::Converged) {
                return 3;
            }
        }

        const auto [residual, tolerance] = session.check();
        if (!std::isfinite(residual) || !std::isfinite(tolerance) || residual > tolerance) {
            return 3;
        }

        const auto fields = session.fields(true);
        const auto& step = session.step();
        consume(step ? step->index_ : 0, fields);
        session.commitStep();
    }
    return 0;
}
~~~

`fields(true)` 包含场快照 `snapshot_`。通过 `monitors_` 读取监测值，通过 `energy_` 读取热量诊断。只需监测或热量诊断时传入 `false`。若要取得瞬态初态，在 `assemble()` 成功后、首次 `beginStep()` 前调用 `fields(true, true)`。消费者可在回调内保存所需数据，再进入下一步。变物性配置及可用输出字段见 [算例说明](case.md)。

### 分别配置求解器、预条件子和平滑器

先构造各角色的配置，再将组件交给上一层。最后调用求解器的 `setup(matrix)`，该调用会准备预条件子及其平滑器。AMG 可分别接收前平滑、后平滑和粗层回退工厂。工厂每次返回一个新实例，前后平滑可使用不同的类型和设置。

~~~cpp
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Preconditioner/Amg.cuh>
#include <Backend/Solver/Smoother/Jacobi.cuh>
#include <memory>
#include <utility>

emberfield::SolveResult<double> solveMatrix(
    const emberfield::CsrMatrix<double>& matrix,
    const emberfield::Vector<double>& rhs,
    emberfield::Vector<double>& x) {
    using namespace emberfield;
    const JacobiSmrOptions<double> pre{1, 0.75};
    const JacobiSmrOptions<double> post{2, 0.75};
    Amg<double>::SmootherFactories smoothers;
    smoothers.pre_ = [pre] { return std::make_unique<Jacobi<double>>(pre); };
    smoothers.post_ = [post] { return std::make_unique<Jacobi<double>>(post); };

    AmgPreOptions<double> amgOptions;
    amgOptions.maxLevels_ = 12;
    auto preconditioner = std::make_unique<Amg<double>>(amgOptions, std::move(smoothers));

    BiCgStabSolverOptions<double> solverOptions;
    solverOptions.relativeTolerance_ = 1e-8;
    BiCgStab<double> solver(solverOptions, std::move(preconditioner));
    solver.setup(matrix);
    return solver.apply(rhs, x);
}
~~~

`x` 应先保存初值。检查返回的 `status_` 后再使用求解结果。Richardson 接收 `RichardsonSolverOptions` 和一个预条件子，可搭配 `JacobiPreconditioner` 或 `BlockSor`。算例 JSON 可选的方法和参数以[算例配置](case.md)为准。

Chebyshev 半迭代通过 Backend API 使用。按用途包含对应目录下的 `Chebyshev.cuh`。

| 用途 | 类与配置 | 谱区间 |
| --- | --- | --- |
| 平滑 | `ChebyshevSmoother`、`ChebyshevSmrOptions` | 对角预条件后算子的目标谱段。 |
| 预条件 | `ChebyshevPreconditioner`、`ChebyshevPreOptions` | 对角预条件后算子的正谱区间。 |
| 求解 | `Chebyshev`、`ChebyshevSolverOptions` | 覆盖实际预条件后算子的谱。默认用恒等预条件。 |

平滑器和预条件子默认在 `setup(matrix)` 中自动选段。上端点取对角缩放矩阵的最大绝对行和并乘以 1.01，下端点取上端点乘 `spectralLowerFraction_`（默认 0.1）。也可为这两种接口同时填写 `lowerEigenvalue_` 和 `upperEigenvalue_`，直接使用指定区间。独立求解器须显式填写区间，覆盖所用预条件算子的正谱。

平滑器与求解器的 `apply(rhs, x)` 从已有 `x` 开始，预条件子的输出向量只需分配。以下示例假定 `matrix` 对称正定、已知谱区间且初值和右端在矩阵设备上。

~~~cpp
#include <Backend/Solver/Iterative/Chebyshev.cuh>

emberfield::SolveResult<double> solveWithChebyshev(const emberfield::CsrMatrix<double>& matrix,
    const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x, double lower, double upper) {
    emberfield::ChebyshevSolverOptions<double> options;
    options.lowerEigenvalue_ = lower;
    options.upperEigenvalue_ = upper;
    emberfield::Chebyshev<double> solver(options);
    solver.setup(matrix);
    return solver.apply(rhs, x);
}
~~~

分块预条件子分别使用 `BlockSor`、`BlockSsor` 和 `BlockCholesky`，头文件位于 `Backend/Solver/Preconditioner/`。分块平滑器使用同名头文件，位于 `Backend/Solver/Smoother/`，类名分别为 `BlockSorSmoother`、`BlockSsorSmoother` 和 `BlockCholeskySmoother`。配置类型定义在各目录的 `Options.cuh` 中。正向和反向 SOR 通过 `BlockSorPreOptions::backward_` 或 `BlockSorSmrOptions::backward_` 选择。

因子化稀疏近似逆预条件子通过 Backend C++ API 使用，头文件为 `Backend/Solver/Preconditioner/Fsai.cuh`。传给 `setup(matrix)` 的矩阵必须非空且对称正定。输入 CSR 支持 32 位和 64 位索引，生成的因子须满足 32 位容量限制。`FsaiPreOptions::maxRowEntries_` 包含对角项，取值为 1 至 16，默认 16。可通过构造函数独立指定前后平滑工厂。

~~~cpp
#include <Backend/Solver/Preconditioner/Fsai.cuh>

emberfield::FsaiPreOptions<double> options;
options.maxRowEntries_ = 8;
emberfield::Fsai<double> preconditioner(options);
preconditioner.setup(matrix);
preconditioner.apply(rhs, correction);
~~~

`rhs` 和已分配的 `correction` 应当与矩阵等阶且同设备。`apply` 覆盖输出，矩阵变更后须重新调用 `setup`。

GMRES 通过 Backend C++ API 使用，头文件为 `Backend/Solver/Iterative/Gmres.cuh`。
`GmresSolverOptions` 的 `restart_` 为正整数，默认 30。`maxIterations_` 是跨重启周期累计的总步数上限。
预条件子默认为恒等，也可向构造函数传入针对原矩阵的固定线性预条件子。矩阵须为非空有限 CSR 方阵，
右端与已写入初值的解向量须与矩阵等阶、同设备。对同一矩阵的后续右端可复用已完成的准备。

~~~cpp
#include <Backend/Solver/Iterative/Gmres.cuh>

emberfield::GmresSolverOptions<double> options;
options.restart_ = 20;
options.relativeTolerance_ = 1e-8;
emberfield::Gmres<double> solver(options);
solver.setup(matrix);
const auto report = solver.apply(rhs, x);
if (report.status_ == emberfield::SolveStatus::Converged) {
    // x 通过真实残差检查。
}
~~~

## CLI

~~~text
emberfield <case.json> [--output-root PATH] [--output NAME] [--resource-limits PATH] [--ui auto|tui|plain] [--no-wait]
emberfield --help
emberfield --version
~~~

| 参数 | 用法 |
| --- | --- |
| `case.json` | 必填的 UTF-8 算例 JSON 路径。算例内的相对网格路径以 JSON 所在目录为基准。 |
| `--output-root PATH` | 输出根目录，默认实际可执行文件所在目录。相对路径以启动工作目录为基准。 |
| `--output NAME` | 根目录下的单级结果目录名。默认取算例文件名去掉最后的扩展名，如 `plate.v2.json` 对应 `plate.v2`。使用普通目录名，避开路径分隔符、控制字符和系统保留名称。 |
| `--resource-limits PATH` | 指定资源配置文件。相对路径以启动工作目录为基准。省略此选项时使用默认预算和算例中的输出预算。 |
| `--ui auto\|tui\|plain` | 默认 `auto`，按终端能力选择界面。`tui` 要求交互终端。`plain` 使用普通终端输出。 |
| `--no-wait` | TUI 结束后立即退出。普通终端输出本身无需等待。 |
| `-h`、`--help`、`--version` | 显示帮助或版本，无需初始化 CUDA。 |

CLI 将根目录与目录名组合成实际输出路径，优先于算例中的 `output.directory`。命令行运行多个结果时可分别指定目录名。覆盖已有结果由算例中的 `output.overwrite` 控制。若提示输出路径包含符号链接或重解析点，改用实目录作为输出根目录。在 Windows 上从目录联接进入仓库时，也可切换到真实工作目录再运行。

以下命令从仓库根目录执行，假定 `emberfield` 可以直接调用。Windows PowerShell 中若从构建目录调用，可将命令名换成实际的 `emberfield.exe` 路径。

~~~bash
emberfield example/cases/steady.json --output-root ./results --output plate-steady --ui plain
emberfield example/cases/transient.json --output-root ./results --output plate-transient --resource-limits limits.json
~~~

| 退出码 | 含义 |
| --- | --- |
| 0 | 运行完成，或成功显示帮助和版本。 |
| 1 | 资源配置、运行、后处理或输出错误。 |
| 2 | 算例读取、绑定、离散准备或时间调度预检失败。 |
| 3 | 求解失败或候选解未通过残差验收。 |
| 130 | 在安全边界响应中断。 |

命令行参数语法错误使用 CLI 参数解析器的退出码。批处理可使用 `--ui plain`，并从结果文件读取结构化状态。

## TUI

TUI 在启用了 `EMBERFIELD_BUILD_TUI` 的 Linux 构建中可用。自动模式要求输入输出均为交互终端、`TERM` 有效且非 `dumb`，窗口至少 40 列、18 行。Windows 原生构建使用普通 CLI。显式请求 `--ui tui` 时，如果终端或构建不支持，程序会在计算前报错。

~~~bash
emberfield example/cases/transient.json --ui tui --output-root ./results --output plate-tui
~~~

| 界面内容 | 阅读方式 |
| --- | --- |
| 标题与状态 | 从 85 列、24 行起显示完整字符画和双面板，右侧 CASE 面板的 Status 行显示当前阶段。较小窗口显示紧凑布局。 |
| 阶段进度 | 数值组装可能显示当前阶段已处理的单元或边界数。没有可计量进度的阶段显示旋转指示器。 |
| 求解进度 | 按残差接近收敛阈值的程度显示，数值波动时进度可能回退。显示 100% 后仍应等待验收和输出状态。 |
| 总时间步 | 按已发布并接受的实际时间步计数，包含表达式分段端点插入的步，初态单独显示。 |
| 详细信息 | 从 32 行起显示更多进度，从 36 行起显示最近消息。显存读数反映设备整体使用情况。 |

运行中使用 `Q`、`Esc` 或 `Ctrl+C` 请求取消。界面会在安全边界结束计算并返回退出码 130。结束后可用 `Enter`、`Q` 或 `Esc` 离开。窗口缩至最低尺寸以下时，运行转为普通终端输出并继续。

## 文件说明

- 算例结构、物理字段和完整示例见 [算例配置](case.md)。
- 分阶段预算、默认值和覆盖顺序见 [资源限制配置](limits.md)。
- 结果文件、字段、单位及读取规则见 [结果文件](result.md)。
