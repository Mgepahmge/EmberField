# 结果文件

## 文件清单

一次 CLI 运行在一个结果目录中发布以下文件。摘要中的文件路径相对于该结果目录。

| 文件 | 生成条件与内容 |
| --- | --- |
| `run-summary.json` | 归档初始化后生成。记录有效算例、运行状态、统计、诊断、已发布文件及表格的有效范围。 |
| `steps.csv` | 记录瞬态初态、通过验收的步及已记录的失败尝试。稳态结果使用步号 0。 |
| `monitors.csv` | 配置监测时生成。一个监测量对应一行。 |
| `boundary.csv` | 启用热量诊断时生成。一个功率条目对应一行。 |
| `run.log` | UTF-8 文本日志，包含事件、阶段和诊断信息。 |
| `fields/state_0000000000.vtu` | 按输出设置保存的场快照。文件名包含至少十位的零填充十进制步号。 |
| `temperature.pvd` | 瞬态至少保存一帧时生成，列出所保存的 VTU 及各帧的物理时间。 |

瞬态初态步号为 0，推进步从 1 开始。CSV 的记录频率独立于场保存间隔。稳态的物理时间和步长为空，也没有 PVD 索引。

## 运行摘要 JSON

`schemaVersion` 是 JSON 整数 `1`。计数、标签、字节数和步号字段通常使用十进制字符串，避免大整数精度损失。维数和场分量数使用 JSON 整数，物理量与计时为 JSON 数字。缺失值用 `null`。嵌入的 `input.effectiveCase` 遵循算例配置的字段类型。

| 字段 | 含义 |
| --- | --- |
| `runId`、`program` | 运行标识及程序信息。`program` 包含 `name`、`version`、`gitCommit`。缺少提交信息时为 `null`。 |
| `startedAt`、`finishedAt` | 运行开始和结束时间字符串。运行中结束时间为空。 |
| `analysis` | `steady` 或 `transient`。 |
| `status` | 总体状态，取 `running`、`completed`、`interrupted` 或 `failed`。 |
| `solveStatus`、`outputStatus` | 分别报告求解与输出状态。例如求解中断后仍可能完成归档收尾。`outputStatus` 可为 `running`、`completed` 或 `failed`。 |
| `lastAcceptedStep`、`lastAcceptedTimeS` | 最近通过数值验收的步号及其物理时间。 |
| `lastPersistedStep` | 最近完成结果提交的步号。与数值验收的步号可以不同。 |
| `completedSteps` | 已完成的推进步数，稳态及瞬态初态均为 `"0"`。 |
| `input` | `caseFile`、`meshFile` 记录来源路径，`effectiveCase` 记录生效的配置，`timeEvaluation` 描述瞬态采样。 |
| `mesh` | `dimension`、`elementFamilies`、`coordinateScale`、`thicknessM` 描述活动网格。源节点及单元数为 `sourceNodeCount`、`sourceCellCount`，活动点及单元数为 `pointCount`、`cellCount`，另有 `dofCount` 和矩阵条目数 `nnz`。 |
| `dictionaries` | 包含 `materials`、`boundaries`、`physicalGroups`、`monitors`。可按材料索引、条件 ID 或物理组维数与标签对照文件。监测包含原始 `definition` 和 `resolved` 定位。 |
| `fieldDefinitions` | 每项包含 `name`、`association`、`components`、`unit`、`representation`。 |
| `frames` | 已提交场帧数组。每项含 `step`、`timeS`、`kind`、`path`、`bytes`。 |
| `tables` | 包含 `steps`、`monitors`、`boundary`。启用的表含 `path`、`committedRows`、`committedBytes`，未启用的表为 `null`。 |
| `timingS` | 各阶段累计秒数，包含 `input`、`preparation`、`assembly`、`solverSetup`、`solve`、`postprocess`、`output`、`total`。 |
| `diagnostics` | `warningCount`、`errorCount`、`truncated` 及 `lastError`。最近错误包含 `code`、`stage`、`message` 和可空的 `step`。 |
| `backupDirectory` | 覆盖时保留的旧结果位置。没有备份时为 `null`。 |

瞬态的 `input.timeEvaluation` 包含 `sampling: "backwardEulerRightEndpoint"`、`eventAlignment: "tableKnots"`、`nominalStepS`、`eventCount` 和 `plannedStepCount`。`eventCount` 统计去重后的内部事件，`plannedStepCount` 为预检步数。两者均为十进制字符串，尚无计数时为 `null`。稳态的 `timeEvaluation` 为 `null`。

监测定位中，节点给出 `nodeTag`、`dofIndex`，空间点给出 `cellRow`、`barycentric`、`samplePositionM`、`effectiveToleranceM`，区域给出 `cellCount`、`volumeM3`。

## CSV 表格

使用 UTF-8、逗号分隔和 CRLF 行结束符。含逗号、双引号或换行的字段可由双引号包围，字段内的双引号以两个双引号表示。使用 CSV 解析器读取。各表 `record` 从 1 起独立计数，`step` 为算例步号，`time_s` 为物理时间。不可用的数值单元格留空。

### steps.csv

| 列 | 含义与单位 |
| --- | --- |
| `record`、`step`、`time_s`、`dt_s` | 表内编号、算例步号、物理时间及本步持续时间，时间单位为 s。 |
| `kind`、`status` | `initial` 的状态为 `provided`，`accepted` 为 `converged`，`failedAttempt` 记录失败状态。 |
| `iterations`、`solver_residual_l2`、`solver_relative_residual` | 求解迭代次数、求解器残差二范数及相对残差。 |
| `accepted_residual_l2` | 本步验收使用的残差二范数。 |
| `temperature_min_k`、`temperature_max_k` | 活动域温度范围，K。 |
| `stored_energy_j`、`storage_power_w` | 储热量 J、储能变化率 W。 |
| `source_power_w` | 体源净输入功率 W。 |
| `prescribed_flux_out_w`、`convection_out_w`、`dirichlet_out_w` | 规定通量、对流及规定温度总反力的外向功率，W。正值表示外流。 |
| `balance_error_w`、`balance_tolerance_w`、`balance_status` | 热量平衡误差、容差及诊断状态。`warning` 表示超出诊断容差，求解验收状态由 `kind` 和 `status` 判断。 |
| `setup_s`、`solve_s`、`postprocess_s` | 本步求解准备、求解与后处理耗时，s。 |
| `frame_path`、`error_code` | 可选 VTU 相对路径与失败错误代码。 |

初态可有储热量，动态平衡数值为空。关闭热量诊断时，热量数值列为空。

### monitors.csv

| 列 | 含义 |
| --- | --- |
| `record`、`step`、`time_s` | 监测表编号、算例步号及时间。 |
| `monitor_id`、`monitor_kind` | 配置的 ID 和类型，类型可为 `node`、`point` 或 `region`。 |
| `quantity`、`value`、`unit` | 节点及空间点温度以 `temperature` 记录，区域使用配置的统计量名。温度单位为 `K`，储热量为 `J`。 |
| `status`、`error_code` | 已发布监测值的状态为 `valid`，错误代码为空。 |

以下两行来自板材升温算例的同一个初态。

~~~csv
record,step,time_s,monitor_id,monitor_kind,quantity,value,unit,status,error_code
1,0,0,body,region,temperatureMean,300,K,valid,
2,0,0,body,region,storedEnergy,11700000,J,valid,
~~~

### boundary.csv

| 列 | 含义 |
| --- | --- |
| `record`、`step`、`time_s` | 功率表编号、算例步号及时间。 |
| `boundary_id`、`boundary_kind` | 边界 ID 和类型。`flux` 对应算例的 `outwardFlux`，也可出现 `convection` 或 `temperature`。规定温度总反力行的 `boundary_id` 为空。 |
| `aggregation` | `definition` 表示按自然边界定义汇总，`allConstrainedDofs` 表示所有规定温度自由度的总反力。 |
| `power_out_w`、`status` | 外向功率 W，正值表示外流。已发布的功率条目状态为 `valid`。 |

## VTU 与 PVD

VTU 是 VTK XML `UnstructuredGrid`。ASCII 将数值直接放在 XML 中。默认 `appendedRaw` 使用小端序追加二进制数据，每块以 `UInt64` 字节长度开头。读取默认格式时使用支持 VTK 原始追加块的工具，例如 ParaView。

| 区域 | 数组与含义 |
| --- | --- |
| `Points` | 三分量点坐标，单位 m。 |
| `Cells` | `connectivity` 为零基点索引，`offsets` 为单元在连接数组中的结束偏移，`types` 为 VTK 单元类型。 |
| `PointData` | `temperature` 为一分量温度 K。`sourceNodeTag` 为网格节点标签，`dofIndex` 为温度自由度索引。 |
| `CellData` | 可选 `temperatureGradient`（K/m）和 `heatFlux`（W/m²）均为三分量。另有 `sourceCellTag`、`sourceCellRow`、`materialIndex`、`hasEntity`、`entityDimension`、`entityTag`。标签与索引各自独立，实体字段由 `hasEntity` 标记是否有效。 |
| `FieldData` | `emberfieldSchemaVersion`、`dimension`、`coordinateScale`、二维的 `thickness`、`stepIndex`、`sampleKind` 及瞬态的 `TimeValue`。初态 `sampleKind` 为 0，接受场为 1。 |
| `FieldData` 物理组 | 第 i 个输出单元的物理组条目在 `physicalGroupOffsets[i]` 到 `physicalGroupOffsets[i+1]` 的半开区间内。对应维数和标签见 `physicalGroupDimensions` 与 `physicalGroupTags`。 |

PVD 是 VTK XML `Collection`，其中各 `DataSet` 的 `timestep` 为秒，`file` 是相对于 PVD 的 VTU 路径。例如一个包含初态和两帧推进结果的索引可以含有以下条目。

~~~xml
<Collection>
  <DataSet timestep="0" group="" part="0" file="fields/state_0000000000.vtu"/>
  <DataSet timestep="1" group="" part="0" file="fields/state_0000000002.vtu"/>
  <DataSet timestep="2" group="" part="0" file="fields/state_0000000004.vtu"/>
</Collection>
~~~

在 ParaView 中打开 PVD 可浏览已保存的瞬态帧，打开单个 VTU 可查看对应状态。

## 读取已发布的数据

1. 先读取 `run-summary.json`，检查 `status`、`solveStatus`、`outputStatus`。运行中断或输出失败时仍可能有可读结果。
2. 通过 `frames` 确认可消费的场帧。最终时刻即使已经通过验收，也可能因保存间隔或输出错误而缺少 VTU。
3. 每张 CSV 读取 `committedBytes` 指定的字节前缀，再按 `committedRows` 核对数据行数。字节前缀包含表头，记录数从首条数据开始计。
4. 读取失败详情时结合 `diagnostics.lastError`、`run.log` 及已提交的 `failedAttempt` 记录。

结果目录的路径分量须避开符号链接与 Windows 重解析点。允许覆盖的旧结果会移到同级备份目录。写入期间同级的 `.emberfield-lock` 后缀目录表示该结果路径被占用。进程异常退出后可能遗留锁、孤立文件或 `running` 摘要，读取时以已提交清单和表格前缀为准。
