# 算例配置

算例由一个 UTF-8 JSON 文件和该文件引用的 Gmsh 网格组成。网格提供活动域和边界的物理组，JSON 指定材料、物理条件、求解选项及输出请求。键名及枚举值区分大小写。每个对象拒绝未知键和重复键。正整数选项应写成 `1` 等整数字面量，布尔值使用 `true` 或 `false`。所有物理数值取有限值。

## 根字段

| 字段 | 要求 | 含义 |
| --- | --- | --- |
| `schemaVersion` | 必填整数，目前为 `1` | 算例协议版本。 |
| `name`、`description` | 可选字符串 | 算例显示名及说明。 |
| `mesh`、`analysis` | 必填对象 | 网格来源、空间和活动域。 |
| `materials`、`materialAssignments` | 必填非空数组 | 材料目录及活动域上的材料分配。 |
| `sources`、`boundaries` | 可选数组，默认空 | 体源及边界条件。 |
| `boundaryPolicy` | 可选对象 | 未覆盖边界及叠加规则。 |
| `initialState`、`time` | 瞬态必填，稳态禁止 | 初始温度及物理时间区间。 |
| `discretization`、`linearSolver`、`output` | 可选对象 | 离散、求解及输出选项。 |

## 网格与分析

| 字段 | 要求与含义 |
| --- | --- |
| `mesh.path` | 必填，MSH 文件路径。相对路径以算例 JSON 所在目录为基准。 |
| `mesh.format` | 默认 `msh`，仅接受该值。支持 MSH 2.2 与 4.1 的 ASCII 和二进制文件。 |
| `mesh.coordinateScale` | 默认 `1`，严格正。缩放后的坐标单位为 m，例如毫米网格用 `0.001`。 |
| `analysis.type` | 必填，`steady` 或 `transient`。 |
| `analysis.space` | 必填，`planar2d` 或 `solid3d`。活动单元分别使用 Triangle3 或 Tet4。 |
| `analysis.domain` | 必填区域选择器，选出维数为 2 或 3 的活动域。 |
| `analysis.thickness` | 二维必填，严格正，单位 m。三维禁止提供。 |
| `analysis.geometryTolerance` | 默认 `1e-12` m。二维活动节点缩放后的 z 坐标须处于全局 XY 平面的允许容差内。 |

### 区域选择器

区域选择器用于活动域、材料分配、体源、边界、初始覆盖和区域监测。

| `kind` | 其他字段 | 选择结果 |
| --- | --- | --- |
| `physicalGroup` | `dimension` 为 0 至 3 的整数，`tag` 为正整型标签或 `name` 为非空名称，二选一 | 选择对应维数的物理组。按名称选择时，同维名称必须唯一。 |
| `union` | `items` 为非空选择器数组 | 选中任一子选择器的成员。 |
| `intersection` | `items` 为非空选择器数组 | 选中所有子选择器共有的成员。 |
| `difference` | `base`、`remove` 均为选择器 | 从 `base` 中移除 `remove` 选中的成员。 |

集合操作的各分支须同维，最终选择必须非空。材料、体源和初始覆盖选择活动域内的同维单元。边界选择低一维的活动域外侧，二维用线组，三维用面组。内部侧或孤立边界单元无法用作外边界。区域监测使用所选区域与活动域的非空交集。

~~~json
{
  "kind": "difference",
  "base": {"kind": "physicalGroup", "dimension": 2, "name": "plate"},
  "remove": {"kind": "physicalGroup", "dimension": 2, "tag": 12}
}
~~~

## 标量值

密度、体热源、边界参数和初始温度的常量写作 `{"kind": "constant", "value": 300}`，两个字段均必填。温度使用绝对温度 K，数值非负。体源和外向通量允许负值。

瞬态体源、规定温度、外向通量、换热系数和环境温度也接受时间表。密度和初始温度只接受常量。

| 时间表字段 | 要求与含义 |
| --- | --- |
| `kind` | 必填 `timeTable`。 |
| `interpolation` | 必填。`linear` 在相邻点之间线性取值，至少两点。`previous` 保持上一节点的值，到达新节点时立即使用新值，至少一点。 |
| `outside` | 默认 `error`，表须覆盖整个计算区间。`hold` 在表两侧延续首末值。 |
| `points` | 必填数组，每项含数值 `time` 和 `value`。时间以绝对秒数表示，按严格递增顺序填写，值沿用父字段单位和范围。 |

区间内的表节点成为时间步端点，重合时刻只计一次。各步按步末时刻取得源和边界值。输出步号及 `time.maxSteps` 以实际执行的步数为准。

~~~json
{
  "kind": "timeTable",
  "interpolation": "linear",
  "outside": "error",
  "points": [
    {"time": 0, "value": 300},
    {"time": 2, "value": 304}
  ]
}
~~~

## 材料、体源与边界

| 位置 | 字段 | 要求与含义 |
| --- | --- | --- |
| `materials[]` | `id`、`displayName` | `id` 必填且唯一，`displayName` 为可选显示名。 |
| `materials[]` | `conductivity` | 必填且严格正，单位 W/(m K)。 |
| `materials[]` | `density`、`specificHeat` | 热容量的一种输入方式，两者同时提供且严格正，单位为 kg/m³、J/(kg K)。 |
| `materials[]` | `volumetricHeatCapacity` | 热容量的另一种输入方式，严格正，单位 J/(m³ K)，与密度和比热方式互斥。瞬态材料须选择一种方式，稳态可省略。 |
| `materialAssignments[]` | `id`、`region`、`material` | 均必填。区域内的单元使用 `material` 指向的材料 ID，每个活动单元须恰好分配一次。 |
| `sources[]` | `id`、`region`、`kind`、`value` | 均必填。`kind` 为 `volumetric`。体源值为单位体积热功率 W/m³，重叠体源相加。 |
| `boundaries[]` | `id`、`region`、`kind` | 均必填。同一列表内 ID 唯一，专有字段按类型填写。 |

### 材料函数

`conductivity`、`specificHeat` 和 `volumetricHeatCapacity` 使用表达式对象。形参代表局部绝对温度，单位 K，返回数值采用该材料字段的单位。常物性也使用这一格式，例如 `{"argument": "T", "default": "12 + 2 * 3"}` 表示常量 18。

| 字段 | 类型 | 要求 |
| --- | --- | --- |
| `argument` | 字符串 | 必填，仅由 ASCII 字母组成，区分大小写。内置函数和常数的名称保留。 |
| `intervals` | 二元组数组 | 可省略，等价于空数组。区间左闭右开，左端点须小于右端点。按左端点递增且互不重叠，可相邻或留空隙。端点通常为有限数字。仅首段左端和末段右端可分别写字符串 `"-inf"` 和 `"+inf"`。 |
| `expressions` | 字符串数组 | 可省略，等价于空数组。数量须与区间一致，按下标对应。 |
| `default` | 字符串 | 必填。未命中任何区间时使用，可以引用形参。 |

表达式支持十进制数和科学计数法、括号、一元正负号、`+`、`-`、`*`、`/`、`^`，以及常数 `pi` 和 `e`。函数包括 `sin`、`cos`、`tan`、`log`、`exp`、`sqrt`、`abs`、`min`、`max`。三角函数使用弧度，`log` 为自然对数，`min` 和 `max` 各接收两个实参。乘方右结合，优先于左侧的一元正负号。每条公式最多 1024 字节，语法嵌套和求值栈也受容量限制。

~~~json
{
  "argument": "T",
  "intervals": [[300, 500]],
  "expressions": ["15 + 0.02 * (T - 300)"],
  "default": "15"
}
~~~

示例在 400 K 取 17，在右端点 500 K 使用默认公式取 15。加载时会解析并校验全部材料公式。无分段且默认公式可折叠为常量时，求解直接使用该数值。若活动材料在本次分析用到的参数包含分段或引用温度，算例仍可加载和写回，准备求解时会报告 `TEMPERATURE_DEPENDENT_MATERIAL_UNSUPPORTED`。稳态只按导热率分派，瞬态还检查实际使用的热容量。

### 边界条件

| 边界 `kind` | 必填专有字段 | 值与单位 |
| --- | --- | --- |
| `temperature` | `temperature` | 规定温度，非负，K。 |
| `outwardFlux` | `flux` | 外向热流密度，W/m²。正值流出，负值流入。 |
| `convection` | `coefficient`、`ambientTemperature` | 换热系数为非负 W/(m² K)，环境温度为非负 K。 |

`boundaryPolicy.defaultBoundary` 仅接受 `adiabatic`，未指定的外侧默认绝热。`boundaryPolicy.naturalOverlap` 默认为 `error`，也可选 `add`，使同侧的通量和对流贡献可以叠加。同侧的规定温度与自然边界互斥。共享温度自由度上的规定温度必须在整个运行区间相容。

## 初态、时间与求解选项

| 字段 | 要求与含义 |
| --- | --- |
| `initialState.defaultTemperature` | 瞬态必填，活动域的默认绝对温度。 |
| `initialState.overrides` | 可选数组，默认空。每项必填 `id`、`region` 和 `temperature`。覆盖区域不可重叠，共享自由度的初温须一致。起点初温须满足当时的规定温度。 |
| `time.start`、`time.end`、`time.step` | 瞬态必填，单位 s。`end > start`，`step > 0`。末步可缩短。 |
| `time.method`、`time.maxSteps` | 方法默认且仅接受 `backwardEuler`。步数上限默认 `1000000`，为正整数。 |
| `discretization.family`、`order`、`quadrature` | 默认依次为 `lagrangeContinuous`、`1`、`auto`，当前热求解支持该组合。 |
| `linearSolver.method` | 默认 `bicgstab`，也可选 `cg`。使用 CG 时系统须满足对称正定条件。 |
| `linearSolver.relativeTolerance`、`absoluteTolerance` | 默认 `1e-8`、`1e-12`，均非负且至少一项为正。 |
| `linearSolver.maxIterations` | 默认 `1000`，为正整数，须在有符号 int 范围内。 |
| `linearSolver.initialGuess` | 默认 `zero`。瞬态可选 `previousStep`，沿用上一已接受温度作为求解初猜。 |
| `linearSolver.preconditioner` | 对象，提供 `kind` 及该类型允许的可选字段。默认 `{"kind": "identity"}`。 |

| 预条件子 `kind` | 可选字段及默认值 | 使用条件 |
| --- | --- | --- |
| `identity` | 无 | 默认选项。 |
| `diagonal` | 无 | 对角值严格正且倒数有限。 |
| `blockSor` | `blockSize=32`、`omega=1`、`localSweeps=1`、`direction="forward"`、`maxDeviceBytes=536870912` | 仅 BiCGStab，方向可选 `forward` 或 `backward`。 |
| `blockSsor` | `blockSize=32`、`omega=1`、`maxDeviceBytes=536870912` | 要求矩阵数值对称且对角值严格正。 |
| `blockCholesky` | `blockSize=32`、`maxDeviceBytes=536870912` | 要求矩阵数值对称且局部主子块正定。 |

`blockSize` 为 1 至 128，`omega` 在开区间 (0, 2) 内，`localSweeps` 为正整数且不超过 `INT_MAX`。`maxDeviceBytes` 是局部预条件子自身的设备预算，单位字节。

## 输出设置

| 字段 | 默认值 | 用途与约束 |
| --- | --- | --- |
| `output.directory` | `results` | 发布目录。CLI 根据命令行路径规则确定实际目录。 |
| `output.format` | `vtu` | 场格式，仅支持该值。 |
| `output.encoding` | `appendedRaw` | 追加二进制格式，也可选 `ascii`。 |
| `output.fields` | `["temperature"]` | 必须包含温度，可另选 `temperatureGradient`、`heatFlux`，每项只能出现一次。 |
| `output.overwrite` | `false` | 设为 `true` 才允许备份并替换有效的旧 EmberField 结果目录。 |
| `output.schedule` | 瞬态每步 | 仅瞬态可显式给出。对象包含 `kind: "everySteps"` 和正整数 `interval`，按实际步号保存场。 |
| `output.includeInitial` | 瞬态为 `true` | 仅瞬态可显式给出，控制初态场文件。 |
| `output.includeFinal` | `true` | 瞬态强制保存末帧。若末步同时命中保存间隔，只写一次。稳态要求为 `true`。 |
| `output.energy.enabled` | `true` | 输出热量诊断。 |
| `output.energy.absoluteToleranceW` | `1e-8` | 热量诊断的绝对容差，单位 W，非负。 |
| `output.energy.relativeTolerance` | `1e-8` | 热量诊断的相对容差，非负。 |
| `output.monitors` | `[]` | 定义要逐状态记录的监测值。 |
| `output.limits` | 默认资源预算 | 所有字段为正整数。包含 `maxPoints`、`maxCells`、`maxHostBytes`、`maxDeviceBytes`、`maxFrames`、`maxMonitors`、`maxOutputBytes` 及 `batchCells`。其中 `batchCells` 默认 `4096`，表示设备后处理批大小。 |

输出资源预算的默认值及覆盖规则见 [资源限制配置](limits.md)。生成文件及字段见 [结果文件](result.md)。

### 监测项

各项均填唯一 `id` 和 `kind`。

| `kind` | 专有字段 | 约束 |
| --- | --- | --- |
| `node` | `nodeTag` | 必填正整数的十进制字符串，例如 `"1"`。节点须位于活动域。 |
| `point` | `positionM`、`toleranceM` | 三个米制坐标必填，容差为非负米制数值，默认 `1e-10`。点须位于活动域内或允许的定位容差内。 |
| `region` | `region`、`statistics` | 两者必填。统计量数组非空且不重复，支持 `temperatureMin`、`temperatureMax`、`temperatureMean` 及仅瞬态可用的 `storedEnergy`。平均温度按体积加权。 |

## 完整算例

以下瞬态配置可与仓库的 `example/cases/plate.msh` 放在同一目录。网格中的二维组 11 是板体，线组 24 是左侧。示例将左侧温度从 300 K 提升到 304 K，并记录板体平均温度和储热量。

~~~json
{
  "schemaVersion": 1,
  "name": "plate-ramp",
  "mesh": {"path": "plate.msh", "coordinateScale": 0.001},
  "analysis": {
    "type": "transient",
    "space": "planar2d",
    "thickness": 0.01,
    "domain": {"kind": "physicalGroup", "dimension": 2, "tag": 11}
  },
  "materials": [
    {
      "id": "solid",
      "conductivity": {"argument": "T", "default": "15"},
      "volumetricHeatCapacity": {"argument": "T", "default": "3900000"}
    }
  ],
  "materialAssignments": [
    {"id": "body", "region": {"kind": "physicalGroup", "dimension": 2, "tag": 11}, "material": "solid"}
  ],
  "boundaries": [
    {
      "id": "left",
      "kind": "temperature",
      "region": {"kind": "physicalGroup", "dimension": 1, "tag": 24},
      "temperature": {
        "kind": "timeTable",
        "interpolation": "linear",
        "points": [{"time": 0, "value": 300}, {"time": 2, "value": 304}]
      }
    }
  ],
  "initialState": {"defaultTemperature": {"kind": "constant", "value": 300}},
  "time": {"start": 0, "end": 2, "step": 0.5},
  "linearSolver": {"initialGuess": "previousStep"},
  "output": {
    "encoding": "ascii",
    "fields": ["temperature", "temperatureGradient", "heatFlux"],
    "schedule": {"kind": "everySteps", "interval": 2},
    "monitors": [
      {
        "id": "body",
        "kind": "region",
        "region": {"kind": "physicalGroup", "dimension": 2, "tag": 11},
        "statistics": ["temperatureMean", "storedEnergy"]
      }
    ]
  }
}
~~~

仓库还提供可直接读取的 `example/cases/steady.json`、`example/cases/transient.json` 和 `example/cases/time-varying.json`。运行方式见 [用户手册](user_guide.md)。
