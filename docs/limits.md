# 资源限制配置

资源限制文件为 UTF-8 JSON。CLI 通过 `--resource-limits PATH` 显式加载，相对路径以启动工作目录为基准。仓库根目录随附 `limits.json`，安装后通常位于 `share/EmberField/limits.json`。直接运行示例见[用户手册](user_guide.md)。

## 文件结构与覆盖顺序

根对象必须含整数字面量 `"schemaVersion": 1`。下表各分组均为可选对象，各对象内的字段也可分别省略。

- `case`、`mesh`、`space`、`preparation`、`assembly`、`integration` 省略的字段使用模块默认值。
- `output` 逐字段覆盖算例的 `output.limits`。未覆盖的字段优先使用算例值，再使用模块默认值。生效预算可在结果摘要的 `input.effectiveCase.output.limits` 查询。
- 预算值必须为正整数字面量，且不超过 `INT64_MAX` 和目标类型范围。使用 `1000`，避免 `1e3`、`1000.0` 或字符串。
- 文件拒绝未知字段、重复键、错误类型、尾随内容和不支持的版本。资源文件本身使用固定解析上限，分别为 16 MiB、1000000 个 JSON 值、128 层嵌套和单字符串 1 MiB。

## 字段

下表是模块原生默认值；`output` 未覆盖时优先保留算例中的值。字节字段以字节为单位，其余为计数或深度。

| 分组 | 字段 | 默认值 | 含义 |
| --- | --- | --- | --- |
| case | maxBytes | 16777216 | 算例JSON输入字节 |
| case | maxValues | 1000000 | JSON值、物理组索引、区域选择访问和绑定记录的共用计数上限，具体计数独立检查 |
| case | maxStringBytes | 1048576 | 单个字符串或键的字节数 |
| case | maxNesting | 128 | 算例JSON嵌套深度 |
| case | maxSelectorDepth | 64 | 区域选择器递归深度 |
| case | maxDiagnostics | 100 | 保存诊断条数；截断不丢失错误状态 |
| mesh | maxRecords | 100000000 | MSH单数组记录数 |
| mesh | maxBytes | 2147483648 | 整个MSH输入文件字节 |
| space | maxCells | 1000000 | 活动单元数 |
| space | maxLocalDofs | 4000000 | 局部自由度总数 |
| space | maxGlobalDofs | 4000000 | 全局自由度数 |
| space | maxDiagnostics | 100 | 空间构建保存诊断条数 |
| preparation | maxCells | 10000000 | 准备阶段活动单元数 |
| preparation | maxDofs | 10000000 | 准备阶段自由度数 |
| preparation | maxFacetUses | 40000000 | 母侧访问数 |
| preparation | maxAssociations | 100000000 | 条件展开关联总数 |
| preparation | maxDiagnostics | 100 | 准备阶段保存诊断条数 |
| assembly | maxDofs | 10000000 | 符号组装全局维度 |
| assembly | maxStencils | 10000000 | 局部编号模板数 |
| assembly | maxLocalEntries | 64000000 | 所有局部方阵条目总数 |
| assembly | maxNonzeros | 64000000 | 规范CSR条目数，包含显式零 |
| integration | maxElements | 65536 | 单GPU积分批实体数 |
| integration | maxScalars | 16777216 | 单GPU积分批中每个平坦数组的标量数 |
| output | maxPoints | 4000000 | 活动输出顶点数 |
| output | maxCells | 1000000 | 活动输出单元数 |
| output | maxHostBytes | 1073741824 | 后处理主机缓存预算 |
| output | maxDeviceBytes | 536870912 | 后处理设备缓存预算 |
| output | maxFrames | 1000000 | 输出帧数 |
| output | maxMonitors | 1000 | 监测定义数 |
| output | maxOutputBytes | 107374182400 | 输出文件总字节 |

各项预算独立检查。例如活动单元数同时受 `space.maxCells`、`preparation.maxCells` 和 `output.maxCells` 约束。字节预算为对应阶段的检查阈值，实际还需设备和主机有足够资源。`integration.maxElements` 和 `maxScalars` 限制单批，实际批大小也受调用方的批设置约束。`output.limits.batchCells` 属于算例字段，见[算例配置](case.md)。

## 示例

以下文件将绑定记录上限调至 500 万，并允许后处理使用至多 2 GiB 的主机预算。其余字段按覆盖规则确定。

~~~json
{
  "schemaVersion": 1,
  "case": {"maxValues": 5000000},
  "output": {"maxHostBytes": 2147483648}
}
~~~

### 完整默认值

~~~json
{
  "schemaVersion": 1,
  "case": {
    "maxBytes": 16777216,
    "maxValues": 1000000,
    "maxStringBytes": 1048576,
    "maxNesting": 128,
    "maxSelectorDepth": 64,
    "maxDiagnostics": 100
  },
  "mesh": {
    "maxRecords": 100000000,
    "maxBytes": 2147483648
  },
  "space": {
    "maxCells": 1000000,
    "maxLocalDofs": 4000000,
    "maxGlobalDofs": 4000000,
    "maxDiagnostics": 100
  },
  "preparation": {
    "maxCells": 10000000,
    "maxDofs": 10000000,
    "maxFacetUses": 40000000,
    "maxAssociations": 100000000,
    "maxDiagnostics": 100
  },
  "assembly": {
    "maxDofs": 10000000,
    "maxStencils": 10000000,
    "maxLocalEntries": 64000000,
    "maxNonzeros": 64000000
  },
  "integration": {
    "maxElements": 65536,
    "maxScalars": 16777216
  },
  "output": {
    "maxPoints": 4000000,
    "maxCells": 1000000,
    "maxHostBytes": 1073741824,
    "maxDeviceBytes": 536870912,
    "maxFrames": 1000000,
    "maxMonitors": 1000,
    "maxOutputBytes": 107374182400
  }
}
~~~
