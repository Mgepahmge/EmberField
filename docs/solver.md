# 求解组件

## 选择求解器与预条件器

已知离散系统对称正定时可以用 CG，同时要求预条件动作固定、线性且对称正定。非对称系统可以考虑 BiCGStab，并确认一次求解内的预条件动作固定。无论选择哪一种，最终都检查 SolveResult 中的终止状态和真实残差。

对同一系数矩阵的多个右端项，复用 setup 所准备的资源。把 setup 与 apply 分别计时，比较预条件效果时同时记录迭代次数、总耗时和数值报告。

`Smoother<T,I>`、`Preconditioner<T,I>` 和 `Solver<T,I>` 为三个独立的虚接口，
均提供 `setup(matrix)` 与 `apply(rhs, x)`，支持 float/double、32/64 位索引。
平滑器从 x 的初值迭代，预条件子覆盖 x，求解器从初值求解并返回报告。
矩阵必须为非空有限值方阵；各输入位于同一 CUDA 设备。

## 架构与扩展边界

继承仅表达算法角色：Jacobi 是 Smoother，AMG 是 Preconditioner，BiCGStab 是 Solver。
依赖通过组合表达：求解器拥有预条件子，AMG 拥有平滑器，向量拥有 Buffer。
矩阵及向量不从资源管理类继承，避免将存储实现当作数学对象的替代类型。

算法组件负责 setup/apply 的状态管理和步骤编排，通过独立数值运算层完成计算。
GPU 执行、粗化方法和平滑器分别通过各自的接口封装。
新增平滑器实现 Smoother，再通过 AMG 的工厂注入；新增预条件子实现 Preconditioner，
再通过 BiCGStab 的构造函数注入，均不需要派生或改写外层组件。

但接口相容不等于算法相容：本 BiCGStab 依赖固定线性预条件动作。
非线性、按残差自适应或每次改变扫描次数的预条件子需要适配的外层算法。
AMG 的平滑器工厂应返回彼此独立的实例，每层拥有自己的缓存。

setup 保存矩阵快照并分配缓存，改变原矩阵不会影响现有状态。
apply 为同步调用，接受 global/pinned/mapped/managed 向量，保留输出存储策略和地址。
右端项与解允许别名。各实例拥有可变工作区，不支持同一实例的并发 apply。

## Jacobi 平滑器

`<Backend/Solver/Smoother/Jacobi.cuh>` 中的 `Jacobi<T,I>(sweeps, weight)` 使用加权 Jacobi：
`x <- x + weight * D^-1 * (b-A*x)`。默认两次扫描，权重为 2/3。
setup 合并重复 CSR 元素，检查缺失、零及倒数不有限的对角线。
失败的 setup 保留旧状态；无 setup、尺寸不匹配或跨设备调用抛异常。

`linalg::IterationContext` 复用 cuBLAS/cuSPARSE 句柄、SpMV 描述符和工作区。
GPU Jacobi 内核与库调用使用默认流并同步返回。

## AMG 预条件子

`<Backend/Solver/Preconditioner/Amg.cuh>` 的 `Amg<T,I>` 使用 GPU 原生聚合构造层次，算法参考
作者的非公开项目 YHAMG-GPU。层次构造分为以下阶段：

1. GPU 检查 CSR 是否规范；必要时按坐标排序、重复项求和，保留显式零。
2. 每层校验所有值有限、对角非零且倒数有限。以行最大非对角绝对值归一化强度，
   达到阈值的边双向插入，重复方向取最大权重，删除自环。
3. 在强图执行最多 8 轮同步提议及互选接受。等权边按参考的对称 64 位哈希破同值，
   再按邻点编号排序。按根编号前缀和产生连续聚合编号。
4. 收缩强图，跨聚合边取最大权重，再做一阶段同步匹配，合成细到粗映射。
5. 按需进行两轮单点吸收，每轮使用快照。单点只向二、三成员聚合提议，目标按
   强度降序、细点编号升序接收，容量最多四。最后压缩空编号、排序成员并统计。
6. 每个细点的延拓只有一个值为一的条目，`P[i,map[i]]=1`，`R=P^T`。
   将细矩阵条目映射为 `(map[row],map[column],value)`，GPU 排序求和得到粗矩阵。
   每个细条目只映射一次，因此每层 `nnz(Ac)<=nnz(A)`；不构造 SpGEMM 中间矩阵。
7. 达到目标粗阶数、最大层数、空强图或无法收缩时停止。<=64 阶时在 GPU 上执行
   部分主元 LU，主元阈值为 `64*epsilon(double)*max(abs(A))`，缓存因子与交换表。
   奇异/非有限因子或终止层大于 64 阶时，采用固定次数加权 Jacobi。

默认配置：最大 20 层，粗阶数目标 64，两阶段各 8 轮匹配，启用两轮单点吸收，
前后各一次 Jacobi、权重 0.75，粗层 fallback 为 8 次 Jacobi，强度阈值 0.25。
`compactSortKeys_` 仅减少排序键位宽，不改变聚合算法。原生 setup 使用 double/int；
float 与 64 位索引在 GPU 边界转换，迭代计算保持原类型，原生图仍受 int32 容量限制。

`AmgOptions::cycle_` 使用公共枚举 `AmgCycle` 在以下三种调度中选择；调度实现封装于
`src/Backend/Solver/Preconditioner/Amg.cu`，通过受约束的运算适配器组合每层操作：

| 循环 | 递归与初值语义 |
| --- | --- |
| V | 前平滑，限制残差，粗层零初值 V，延拓累加，后平滑 |
| W | 同 V，但对同一粗右端连续执行两次 W；第二次保留第一次粗解 |
| F | 限制原右端，递归 F 得到粗初值，延拓覆盖本层解，再从此初值执行一次 V |

F 使用参考代码的嵌套迭代定义，不能用两个 V 代替。W 中第二次递归若清零则丢失
第一次校正。最粗层若用 LU 则覆盖解；若用 Jacobi 则继续已有初值。apply 每次从零
开始，固定次数维持线性，不自动判断收敛。前后平滑次数可以独立为零。

```cpp
emberfield::AmgOptions<double> amgOptions;
amgOptions.cycle_ = emberfield::AmgCycle::F;
amgOptions.preSweeps_ = 1;
amgOptions.postSweeps_ = 1;
auto preconditioner = std::make_unique<emberfield::Amg<double>>(amgOptions);
emberfield::BiCgStab<double> solver({}, std::move(preconditioner));
```

工厂分别为每层前后平滑建立独立实例，避免共享可变缓存；注入工厂时扫描数由其
返回组件定义，配置为零时跳过对应阶段。粗层 fallback 使用独立 Jacobi。
`levelStatistics()`、`stopReason()`、`coarseSolver()` 与 `lastCycleVisits()` 用于诊断。
setup 以完整临时状态构建，失败保留旧状态。一般非对称、不定或各向异性矩阵不保证收敛。

循环通过独立接口依次执行平滑、残差、限制和延拓，各运算同步返回。
矩阵上下文的规范化和逆对角提取包含主机往返，使用时应将 setup 成本与 apply 成本分别考虑。

## BiCGStab 求解器

`<Backend/Solver/Iterative/BiCgStab.cuh>` 的 `BiCgStab<T,I>` 实现右预条件 BiCGStab，默认使用 AMG。
可通过构造函数传入任意 `std::unique_ptr<Preconditioner<T,I>>`；
`<Backend/Solver/Preconditioner/Identity.cuh>` 提供恒等预条件子，适用于无预条件基线验证。
本项目不使用 cuSOLVER。

```cpp
emberfield::BiCgStabOptions<double> options;
options.relativeTolerance_ = 1e-10;
emberfield::BiCgStab<double> solver(options);
solver.setup(matrix);
auto report = solver.apply(rhs, x);
```

停止条件为 `||b-A*x||2 <= max(atol, rtol*||b||2)`。默认 float 相对容差 1e-5，
double 为 1e-8；较大或病态问题需根据精度和条件数选择可达到的容差。
零右端项时可配置绝对容差；初值已满足条件时报告零次迭代。
所有正常返回路径都重新计算真实残差，防止只凭递推残差误报收敛。
默认每 50 次迭代刷新真实残差并重启递推，候选收敛时也会校验并按需重启。

`SolveResult` 提供 `status_`、`iterations_`、`residualNorm_`、`relativeResidual_`。
状态分别为 `Converged`、`MaxIterations`、`Breakdown`、`NonFinite`。
非收敛状态仍返回当前近似解；无 setup、非法尺寸及库调用错误通过异常报告。
零分母或零正交乘积触发 breakdown；非有限标量触发 NonFinite。
零右端项的 relativeResidual 等于绝对残差。

BiCGStab 的 setup 失败会清空就绪状态，因为注入预条件子的内部异常保证可能不同；
重新成功 setup 后可以继续使用。Jacobi、AMG 的 setup 失败仍保留旧状态。
完整二维 Poisson 示例见 `example/Solver/poisson-amg.cu`。

## CG 求解器

`<Backend/Solver/Iterative/Cg.cuh>` 提供 `Cg<T,I>` 和 `CgOptions<T>`。默认组合恒等预条件子，
对应普通 CG；也可注入 `std::unique_ptr<Preconditioner<T,I>>` 实现 PCG。
矩阵必须对称正定，预条件动作必须固定、线性且对称正定。
恒等预条件子满足 CG 的数学要求；使用 AMG 时还必须满足下述组合条件。

```cpp
#include <Backend/Solver/Iterative/Cg.cuh>

emberfield::CgOptions<double> options;
options.relativeTolerance_ = 1e-10;
emberfield::Cg<double> solver(options);
solver.setup(matrix);
auto report = solver.apply(rhs, x);
```

默认最多迭代 1000 次，float 相对容差为 1e-5，double 为 1e-8，绝对容差为零。
收敛判据、报告、别名处理及输出内存策略与 BiCGStab 一致；setup 失败使求解器失效。
每次返回均重算真实残差，初值收敛时报告零次迭代，迭代上限为零时仅检查初值。
零右端项通常需要合理的绝对容差，其 relativeResidual 等于绝对残差。

默认每 50 次迭代以及递推残差达到阈值时重新计算真实残差；未收敛则重启搜索方向。
过于频繁的刷新会削弱共轭方向的收益，应结合精度和问题条件数选择周期。
非正的 `r^T*z` 或 `p^T*A*p` 报告 Breakdown，非有限标量报告 NonFinite。
这些检查不等价于对称性或正定性认证：setup 不进行全矩阵认证，调用方必须保证数学条件。
所有向量和稀疏运算复用独立的 IterationContext，不使用 cuSOLVER。

### AMG 作为 PCG 预条件子的前提

PCG 要求的是实际应用的近似逆动作 `B: r -> AMG.apply(r)` 固定、线性、对称且正定，
而不只是输入矩阵对称正定。AMG 也可服务于 BiCGStab，因此其合法配置范围比 PCG 的适用范围更宽。
调用方负责选择满足条件的配置；setup 参数检查和 CG 的 Breakdown 检测均不构成数学认证。

对于对称正定输入，使用以下条件构造适用于标准 PCG 的 V/W 循环：

- 输入矩阵为有限值对称正定矩阵，边界条件处理保持对称性，并已消除零空间。
  纯 Neumann 稳态系统须先约束参考温度或在适当子空间处理零空间，不能直接作为一般 SPD 系统使用。
- 一次外层求解内保持 AMG 层次、参数、循环及平滑次数不变；apply 每次从零开始，
  不使用依赖右端项或残差容差的可变内迭代。
- 使用互为转置的限制和延拓以及 Galerkin 粗矩阵。当前聚合传输满足 `R=P^T`，
  粗矩阵为 `Ac=P^T*A*P`；每个聚合非空使 P 满列秩，在精确算术下保持粗矩阵正定。
- 选择 V 或 W 循环，并使前后平滑构成对称配对。使用内置 Jacobi 时，
  前后采用相同正次数及相同权重；两侧均为零不能普遍保证预条件动作正定。
  注入自定义平滑器时，必须另外保证前后动作的转置配对与稳定性，单纯次数相同并不足够。
- 每层 Jacobi 均满足稳定权重条件。令该层系数矩阵为 A，对角矩阵为 D，使用
  `0 < omega < 2 / lambda_max(D^(-1/2)*A*D^(-1/2))` 作为充分条件。
  可用该最大特征值的可靠上界选择保守权重。配置允许的 `(0,2)` 仅是参数范围，
  默认 `jacobiWeight_=0.75` 也不对任意 SPD 矩阵保证上述条件。
- 粗层求解提供相容的固定对称正定动作。非奇异 SPD 粗矩阵的精确逆满足此条件；
  当前主元 LU 在精确算术下实现这一逆动作，不要求必须使用 Cholesky。
  若转入固定次数 Jacobi 回退，粗层也必须满足稳定权重条件，不能仅凭回退完成就认定相容。

上述条件按精确算术给出；浮点归并、类型转换和 LU 求解存在舍入误差，
还需根据精度与条件数选择合理的求解容差，保证各层数值有效。
当前 F-cycle 使用嵌套初值后作 V 修正，一般不保证近似逆动作对称，
不应直接按上述 V/W 条件用于标准 PCG。

满足条件时，通过现有注入接口组合，无需单独的 PCG 类：

```cpp
// amgOptions 需满足各层权重、对称平滑和粗层求解条件。
amgOptions.cycle_ = emberfield::AmgCycle::V;
amgOptions.preSweeps_ = amgOptions.postSweeps_ = 1;
auto amg = std::make_unique<emberfield::Amg<double>>(amgOptions);
emberfield::Cg<double> solver(cgOptions, std::move(amg));
solver.setup(matrix);
auto report = solver.apply(rhs, x);
```

一次求解收敛或少量方向上的正二次型不能证明预条件动作对称正定。
无法保证这些前提时，可使用恒等预条件 CG，或在满足其自身条件时选用 BiCGStab。

## 运算与封装

求解组件通过独立运算组合算法：

- `linalg::inverseDiagonal`：CSR 逆对角线提取与校验。
- `linalg::IterationContext`：缓存 cuBLAS/cuSPARSE 资源，提供 multiply、residual、clear、axpy、scale、dot、norm、jacobi。
- `multigrid::GpuAggregation`：GPU 规范化、强图、完整两阶段聚合和直接 Galerkin 归并。
- `multigrid::restrictAggregates/prolongAggregates`：按成员求和限制和映射延拓累加。
- `multigrid::factorCoarse/solveCoarse`：GPU 小规模主元 LU 及三角求解。
- `multigrid::executeCycle`：受约束且不依赖 GPU 的 V/W/F 调度。
- `linalg::CoarseLu`：仍可独立使用的 CPU 主元 LU，不用于 AMG 的粗层路径。

`linalg` 运算可在求解组件之外独立调用，位于 `Numerics/LinearAlgebra/`。
`multigrid` 运算与传输表为 AMG 编译单元内部组件，通过匿名命名空间限制链接可见性，
不属于安装接口。内部测试在独立测试程序中编译 AMG 实现，与主机基准逐阶段对照。
公共 AMG 头文件不包含这些实现或循环调度定义；层次状态使用不透明类型和独占所有权。
构造、析构和移动操作在源文件中定义，提供 float/double 与 32/64 位索引的四种实例。

## 无侵入迭代观察

`IterationObserver<T>`从CG/BiCGStab同步接收Initial、Iteration、Final标量快照，
包含当前轮号、已有残差、实际停止阈值及递推/真实来源。Final携带SolveStatus，
不代表额外完成一轮，也不能用失败的首轮Final补造首轮基准。零迭代只有Initial/Final。
周期刷新与BiCGStab提前分支在已有真实残差计算后通知，每个已完成轮次只通知一次。
观察不增加范数、SpMV或CUDA同步；回调不可抛异常、重入或修改求解器。

`solver.setObserver(pointer)`返回旧的借用指针；`IterationSubscription<T,I>`在作用域结束恢复旧指针。
观察者及求解器都必须比订阅守卫活得更久，实例仍不支持并发apply或在apply中替换观察者。
复制/移动构造不向新对象传播观察指针，赋值保留目标对象自己的订阅。

正式`runCase`保留四参数重载；六参数重载增加RunObserver及RunControl借用指针，
分别提供阶段/批/迭代事件和原子取消。空观察者仍用普通逐行输出；Finished在数值资源释放后通知。


## 点与局部块预条件动作

`DiagonalPreconditioner<T,I>`在GPU提取正对角并保存逆对角，执行z=D^-1 r。
`BlockRelaxation<T,I>`通过`BlockRelaxationOptions<T>`选择ForwardSor、BackwardSor、Ssor或Cholesky。
每个CUDA线程独立串行处理一个连续主子块，块间采用Jacobi式独立校正，不在同一内核读取其它块更新值。
omega=1的SOR即局部GS，omega=1的SSOR即局部SGS。

默认块大小32、最大128，支持C++显式连续分界blockOffsets_（此时blockSize_须保持默认32）。
SOR从零进行固定localSweeps_次单向扫描。SSOR一次动作严格为
`omega*(2-omega)*(D+omega*U)^-1*D*(D+omega*L)^-1*r`，必须localSweeps_=1。
Cholesky也要求localSweeps_=1、omega_=1，存储各块稠密下三角因子。
SSOR/Cholesky对规范化完整输入做精确数值对称校验，正对角/主元失败直接抛异常，不回退。
单向SOR通常非对称，不能注入标准CG；库接口由调用者保证，算例层主动拒绝。

```cpp
emberfield::BlockRelaxationOptions<double> options;
options.method_ = emberfield::LocalRelaxation::Ssor;
options.blockSize_ = 16;
auto pc = std::make_unique<emberfield::BlockRelaxation<double>>(options);
emberfield::Cg<double> solver({}, std::move(pc));
```

`BlockRelaxationSmoother<T,I>(options,outerSweeps=1,damping=1)`保留x初值，逐外扫描计算完整残差并执行x+=damping*B*(rhs-A*x)。
它与局部预条件动作共享一次独立规范快照，各自拥有可变工作区；外扫描次数与SOR局部扫描次数分别控制。
可通过AMG现有SmootherFactory注入，工厂应每次返回独立实例；不能据此宣称整个AMG周期可用于CG。
本轮未实现SORX残差融合、阶段工厂、IC/ILU或图分块。

setup事务性替换状态；失败保留旧状态。apply支持输入输出别名、四种内存策略，保留输出地址，复用设备缓存。
GPU提取块内CSR、对角检查、精确对称检查和分解；apply只下载单整数状态，不重新分配或下载矩阵。
构建中的计数/状态仍需少量主机回传，调用同步；不等同于完全异步或全进程免分配。
内部布局使用size_t，来源支持32/64位索引，CUB扫描项数显式限制n<INT_MAX。
maxDeviceBytes_默认512MiB，仅限制候选局部状态，旧状态并存和库隐藏临时资源不属于硬限制。

## 局部预条件基准

构建示例后运行`./build/example/local-preconditioners 128 5 32 16`。
参数依次是二维边长、正式重复数、局部块行数、水平耦合权重；每组另预热一次。
系统为A=S*L*S，L为带Dirichlet边界的五点算子，S为确定性正对角缩放，使用已知解生成rhs。
CSV逐次记录预条件构建、100次apply平均耗时、完整求解器setup与solve、迭代次数、独立真实残差和最大解误差。
CG用于Identity/Diagonal/SSOR/Cholesky，BiCGStab用于单向SOR；不同外层算法的迭代次数不可直接比较。
相同容差不代表相同解误差，输出同时验证相对残差<=1e-8与最大绝对解误差<1e-3。
独立pc_setup_ms是额外的分项探测，solver_setup_ms已包含求解器拥有的预条件对象，不能重复相加。
局部行顺序与块大小会影响质量和串行成本；较少迭代不保证较低总耗时。
