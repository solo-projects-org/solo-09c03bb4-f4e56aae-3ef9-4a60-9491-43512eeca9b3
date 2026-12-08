# 室内定位粒子滤波：重采样核查 + 分片 ESS 调度服务

一个 FastAPI 服务，提供两组 API：

1. **系统重采样核查**（`POST /api/resampling/check`）：精确核查一整轮系统
   重采样的可行偏移区间与漏抽概率；
2. **分片 ESS 调度**（`/api/frames/...`）：调度器逐帧登记应到的分片，收集
   各片的修订号、对数权重与片内公共偏移，收齐后用**全量有效样本量
   （ESS）**判断该帧是否建议重采样。

下面先介绍系统重采样核查，再介绍分片 ESS 调度（见"分片 ESS 调度 API"一节）。

室内定位粒子滤波在做**系统重采样（systematic resampling）**时，偶尔会丢掉
仍然带有权重的候选走廊。核查 API 用 FastAPI 对一整轮重采样做精确核查：

- 输入按**累积顺序**排列的粒子 ID、走廊号、**有限十进制对数权重**；
- 给定待查走廊、计划抽数 `N` 与实采父粒子前缀；
- 第 `j` 抽（从 0 编号）探测累积点 `x_j = (u + j) / N`，整轮共用一个从
  `[0, 1/N)` 均匀抽取的偏移量 `u`；
- 前缀无法重放时，**只报首个冲突抽次**；
- 能重放时，返回 `u` 的**完整可行区间**（左闭右开），以及整轮**未抽中该
  走廊**的两个概率：开抽前的无条件概率、已知前缀后的条件概率。

## 数学约定

设归一化权重 `w_i`、累积和 `s_i = Σ_{k≤i} w_k`，粒子 `i` 拥有左闭右开的
累积区间 `[s_{i-1}, s_i)`（`s_{-1}=0`，`s_{M-1}=1`）。

1. **单抽约束**：第 `j` 抽选中粒子 `i` 当且仅当
   `u ∈ [N·s_{i-1} − j, N·s_i − j)`，再与合法域 `[0, 1/N)` 取交。
2. **前缀重放**：把前缀中每个抽次对应的约束区间逐次相交；交集为空的
   第一个抽次即 `first_conflict_draw`，否则交集就是 `u` 的完整可行区间。
3. **未抽中概率**：把所有“某一抽选中目标走廊粒子”的 `u` 区间求并集并
   合并，可行域内未被覆盖的长度占比即未抽中概率。
   - 开抽前：在整个 `[0, 1/N)` 上测量；
   - 已知前缀：在前缀可行区间 `[L, R)` 上做条件测量
     （`u` 在该区间内条件均匀）。

## 精度与平移不变性

全部计算使用 Python `Decimal`，工作精度 60 位：

- 有限十进制对数权重被**逐字精确解析**，拒绝 `NaN`/`Infinity`；
- 归一化直接计算 `w_i = e^(a_i−max a) / Σ_k e^(a_k−max a)`。公共常数
  （包括题目要求的 ±1000）在减法里**逐位抵消**，因此所有对数权重统一
  加/减 1000 后，判定完全一致，区间端点与概率的精确十进制字符串逐位
  相同（远严于 1e-9 的要求）；
- `e^-100000` 这类在 float64 下会下溢成 0 的权重仍被保留；
- 输出同时给出 float 值与 `*_exact` 精确十进制字符串。

## API

`POST /api/resampling/check`

```json
{
  "particle_ids": ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"],
  "corridors": [0, 1, 0, 1, 0, 1, 0, 1],
  "log_weights": ["0", "0", "0", "0", "0", "0", "0", "0"],
  "target_corridor": 1,
  "n": 2,
  "observed_parent_prefix": ["p0"]
}
```

响应（能重放）：

```json
{
  "replayable": true,
  "first_conflict_draw": null,
  "feasible_u_interval": {
    "lower_inclusive": 0.0,
    "upper_exclusive": 0.25,
    "lower_inclusive_exact": "0",
    "upper_exclusive_exact": "0.250",
    "notation": "[lower, upper)",
    "u_domain": "[0, 1/N)"
  },
  "miss_probability_before_prefix": 0.5,
  "miss_probability_given_prefix": 1.0,
  "target_corridor_weight": 0.5,
  "target_corridor_weight_exact": "0.500"
}
```

不能重放时只返回 `replayable=false` 与 `first_conflict_draw`，其余为
`null`。另有 `GET /health` 健康检查；非法输入返回 HTTP 422。

自动生成的交互文档：服务启动后访问 `/docs`。

## 分片 ESS 调度 API

调度器逐帧判断粒子是否该重采样。每个帧先登记该帧**应到的分片**，再收各片
的**修订号**、**有限十进制对数权重**和**该片统一减去的偏移** `offset`。

### 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| `PUT` | `/api/frames/{frame}/shards` | 登记该帧应到的分片（`{"shards": [...]}`） |
| `PUT` | `/api/frames/{frame}/shards/{shard}` | 提交某片某修订的数据 |
| `GET` | `/api/frames/{frame}/ess` | 查询全量 ESS 与建议（可带 `?shards=a&shards=b` 子集） |
| `DELETE` | `/api/frames/{frame}` | 删除整帧 |

提交体：

```json
{
  "revision": 1,
  "particle_ids": ["h0", "h1"],
  "log_weights": ["-1", "-1.5"],
  "offset": "1000"
}
```

### 行为约定

- **缺片**：查询只返回 `{"complete": false, "missing_shards": [...]}`，不
  返回任何 ESS；
- **收齐**：返回参与计算各片的 `revisions` 与全量有效样本量 `ess`
  （`(Σw)²/Σw²`，不做归一化，故等权时为粒子总数）；`ess < 粒子总数 / 2`
  时 `resample_suggested = true`；等于一半时不建议；
- **先还原再集中计算**：先按 `a_i = b_i + offset` 还原每片，再对所有粒子
  统一归一化；结果以该集中计算为准，相对误差 < 1e-9（`ess_exact` 给出
  60 位十进制精确值，`ess_relative_error_bound` 给出保守误差界）；
- **±1000**：各片 `offset` 与对数权重统一同加或同减 1000，ESS 字符串与
  建议逐位不变；
- **修订**：更高修订**整片替换**并回执；当前修订原样重送仍回执
  （`duplicate: true`、`content_digest` 不变）且只计一次；同号异内容
  返回 409；低修订返回 409；
- **并发一致性**：查询在持锁时对全部片做快照，随后在锁外计算，因此返回的
  各片修订号、分片负载与 ESS 必来自**同一份数据**；
- **持久化**：设置 `COORDINATOR_DB` 后每次写入都原子落盘，重启（含容器
  重启）后查询立即使用最新修订。

### 示例：权重最大的分片被下调、建议翻转

帧 7，两片 `heavy` / `light`：

| 修订 | heavy 对数权重 | light 对数权重 | ESS | 建议重采样 |
|---|---|---|---|---|
| rev0 | `0, -3` | `-2, -3` | 1.4903… | **true** |
| rev0 重送 | 原样 | 原样 | 1.4903…（只计一次） | true |
| rev1（下调 heavy） | `-1, -1.5` | `-2, -3` | 2.9253… | **false** |
| rev1 且各片 offset 由 0 改为 1000 | `-1, -1.5` | `-2, -3` | 2.9253…（逐字相同） | false |

把 heavy 的权重整体下调后，heavy 片不再主导，ESS 由 1.49 升到 2.93，
跨过 `N/2 = 2`，建议从"重采样"翻转为"不重采样"。完整实测输出见
`docs/shard_demo_output.txt`，请求体见 `examples/sharding/`。

## 运行

### 方式一：Docker Compose（题目要求）

```bash
docker compose up --build
# 服务监听 http://localhost:8000
./scripts/run_demo.sh             # 系统重采样核查演示
./scripts/run_shard_demo.sh       # 分片 ESS 调度演示（含 ESS 翻转）
```

镜像基于 `python:3.11-slim-bookworm`，运行时依赖已 vendor 到 `./vendor`，
**镜像构建不需要访问包索引**；容器内以非 root 用户运行，自带健康检查。
`/data` 是 docker-compose 的具名卷，分片状态写入 `/data/frames.json`，
容器重启后数据仍在。

### 方式二：本机直接运行（无 Docker 环境时的回退）

```bash
./scripts/run_local.sh           # 等价于 uvicorn app.main:app
./scripts/run_demo.sh
./scripts/run_shard_demo.sh      # 需先按上面启动服务
```

## 演示场景：等权交错走廊

8 个等权粒子，走廊号 `0/1` 交错，`N=2`，待查走廊 1（占一半质量）。
`u ∈ [0, 0.5)` 时：第 0 抽在 `u<0.25` 选 `p0`（走廊 0），否则选 `p1`
（走廊 1）；第 1 抽在 `u<0.25` 选 `p4`（走廊 0），否则选 `p5`（走廊 1）。

| 请求 | 可行 u 区间 | 开抽前未抽中 | 已知前缀后未抽中 |
|---|---|---|---|
| 无前缀（基线） | `[0, 0.5)` | 0.5 | 0.5 |
| **补报一抽** `p0` | `[0, 0.25)` | 0.5 | **1.0** |
| **补报一抽** `p1` | `[0.25, 0.5)` | 0.5 | **0.0** |
| 前缀 `[p0, p5]` | 不可重放，**首个冲突抽次 = 1** | — | — |
| 全部对数权重 +1000 / −1000 | 与对应原请求**逐位相同** | 同 | 同 |

补报一抽如何改变概率：观察到 `p0` 把 `u` 压缩进 `[0, 0.25)`，此时两抽都
落在走廊 0，条件未抽中概率从 0.5 跳到 **1.0**；观察到 `p1` 则跳到 **0.0**。
完整原始响应见 `docs/demo_output.txt`，请求体见 `examples/`。

## 测试

```bash
./scripts/run_tests.sh           # 133 个测试（98 核查 + 35 分片调度）
```

分片 ESS 测试覆盖：

- 与一份**独立的 float64 参考实现**（枚举全部切换边界做穷举分段）随机
  对拍 40 组，端点与概率误差全部 < 1e-9；
- 20 万次蒙特卡洛仿真校验无条件/条件未抽中概率；
- 平移不变性在十进制字符串层面断言端点与概率**逐位相等**；
- 半开区间边界归属、未知前缀 ID、`NaN/Infinity`、布尔值、超长前缀等
  边界与校验测试；
- 分片协议：缺片只报名单、更高修订整片替换、同修订重送回执且只计一次、
  同修订异内容 409、低修订 409；
- ESS 与"还原各片偏移后的集中计算"对拍，相对误差 < 1e-9；各片偏移与对数
  权重统一 ±1000 时 ESS 与建议逐字相同；
- 并发收片下查询的修订号/分片内容/ESS 同一快照；持久化文件重启后生效。

## 目录

```
app/               FastAPI 应用、核查算法与分片协调器
vendor/            镜像内运行时依赖（离线构建）
examples/          核查演示请求（6 个）
examples/sharding/ 分片 ESS 调度演示请求
scripts/           启动/演示/测试脚本
tests/             pytest 测试（对拍参考实现 + 蒙特卡洛 + 分片协调）
docs/              演示实测输出
Dockerfile, docker-compose.yml, requirements*.txt
```
