# 系统重采样核查服务（Systematic Resampling Audit API）

室内定位粒子滤波在做**系统重采样（systematic resampling）**时，偶尔会丢掉
仍然带有权重的候选走廊。本服务用 FastAPI 对一整轮重采样做精确核查：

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

## 运行

### 方式一：Docker Compose（题目要求）

```bash
docker compose up --build
# 服务监听 http://localhost:8000
./scripts/run_demo.sh            # 跑完整演示序列
```

镜像基于 `python:3.11-slim-bookworm`，运行时依赖已 vendor 到 `./vendor`
（cp311 manylinux wheel），**镜像构建不需要访问包索引**；容器内以非 root
用户运行，自带健康检查。

### 方式二：本机直接运行（无 Docker 环境时的回退）

```bash
./scripts/run_local.sh           # 等价于 uvicorn app.main:app
./scripts/run_demo.sh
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
./scripts/run_tests.sh           # 98 个测试
```

- 与一份**独立的 float64 参考实现**（枚举全部切换边界做穷举分段）随机
  对拍 40 组，端点与概率误差全部 < 1e-9；
- 20 万次蒙特卡洛仿真校验无条件/条件未抽中概率；
- 平移不变性在十进制字符串层面断言端点与概率**逐位相等**；
- 半开区间边界归属、未知前缀 ID、`NaN/Infinity`、布尔值、超长前缀等
  边界与校验测试。

## 目录

```
app/            FastAPI 应用与 Decimal 核心算法
vendor/         镜像内运行时依赖（离线构建）
examples/       6 个演示请求
scripts/        启动/演示/测试脚本
tests/          pytest 测试（对拍参考实现 + 蒙特卡洛）
docs/           演示实测输出
Dockerfile, docker-compose.yml, requirements*.txt
```
