# ReHAM v3

[English](README.md) · [两种 RoboLab 评测完整 Prompt](docs/ROBOLAB_EVAL_PROMPTS.md) · [系统架构](docs/ARCHITECTURE.md) · [开源许可](LICENSE)

**ReHAM v3** 将基础模型操作智能体（`gpt-6.2-astra`）与三视角标定 RGB-D 几何融合（`multiview_geometry` + SAM 3.1）、28 行零策略偏置**纯 API 与硬件说明书**（`mechanism notes, not advice`）、3D 轴向姿态构造（`ax=approach:jaw`）及零物理步只读运动学/轨迹预检（`pose_from_axes`、`check_pose`、`preview`）、流形松弛全臂 **TRACE** 无碰撞转运规划（`:yaw_free`、`:orbit`）以及惯性感知柔顺接触控制融为一体。所有评测严格仅使用公开机器人传感器观测，零仿真器真值泄漏（`private_key_matches == 0`）。

| 评测集 | 机器人平台 | 控制频率 | 单局预算 | 单次 TRACE 预算 |
| --- | --- | --- | --- | --- |
| [RoboLab-120](configs/robolab.json) | Franka DROID + Robotiq 2F-85 | 15 Hz | 官方宿主步数预算 | 10 秒 |
| [LIBERO10-Collision](configs/libero.json) | Franka Panda | 20 Hz | 50 次请求，600 秒 | 2 秒 |

---

## RoboLab-120 核心评测指标（`seed=0`，真单次 `Pass@1`，纯公开传感器、零 GT）

仓库原生支持并对比了 **两种官方 RoboLab 终态评测协议**（通过 `--eval-mode` 切换；完整逐字 Prompt 与 JSON Schema 见 [docs/ROBOLAB_EVAL_PROMPTS.md](docs/ROBOLAB_EVAL_PROMPTS.md) 与 [`src/reham/agent/wire.py`](src/reham/agent/wire.py)）：

1. **`self_report`（`--eval-mode self_report`）**：允许机器人自主上报 `s="done"`（`finished`，经 `finish_settle_review` 静置复核通过后结束）或 `s="block"`（`blocked`，判断无恢复空间时提前退出）。
2. **`unlimited`（`--eval-mode unlimited`，默认）**：关闭提前退出（`s ∈ {"exec", "meas"}`），智能体持续执行、复核与纠偏，仅在仿真环境判定 `success` 或时间/步数预算耗尽时结束。

| 评测方式 (`--eval-mode`) | **SR（成功率）** | **Score（官方均分）** | **Inference Time（推理时间）** *(成功局 / 全局 · 单次查询 · 单步均摊)* | **Replan Delay（重规划延迟）** *(停机→运动 p50 · 单轮 exec p50 · TRACE p50)* | 平均调用 *(120 题总计 · Tokens)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`self_report`**（可报 `finished` / `blocked`） | `78 / 120` (**65.00%**) | `0.7919` | `194.6 s` / `274.1 s` (`196.8 s` p50) · `7.48 s/call` · `309.8 ms/step` | `8.65 s` p50 (`11.82 s` mean) · — · TRACE `357.8 ms` | `17.7` (`2,125` · `22.65M`) |
| **`unlimited`** *(仅环境报 `success` 或步数/时间耗尽，默认)* | **`87 / 120` (72.50%)** | **`0.8313`** | `194.4 s` / `330.0 s` (`184.7 s` p50) · `6.37 s/call` · `337.3 ms/step` | **`7.66 s` p50** (`14.84 s` mean) · **`5.45 s`** · TRACE `349.0 ms` | `22.6` (`2,715` · `27.74M`) |

- **SR（Success Rate）**：官方 RoboLab-120 全量 120 题单次采样（`Pass@1`）任务成功率（`seed=0`）。
- **Score**：官方 RoboLab-120 全量 120 题 `Score(total)` 均值（`[0, 1]`）。
- **Inference Time**：官方 `policy_inference_s` 统计的单局策略总推理耗时（含 VLM 推理 + SAM 3.1 分割 + 多视角 3D 测距 + TRACE 轨迹规划，不含仿真物理步进与视频编码），同时列出单次 VLM 请求延迟（`astra.latency_s`）与分摊至 15 Hz 控制步的均摊推理耗时（`policy_inference_avg_ms`）。
- **Replan Delay**：从安全保护停机或检查点进入重规划回合（`model_request`）到物理动作重新启动之间的端到端等待延迟（含连续 `s=meas` 链中位数、单轮 `s=exec` 重规划中位数），以及底层 TRACE 规划器的单次求解中位耗时（`solve_ms_p50`）。

---

## 两种评测方式的 Prompt 契约

两套完整系统提示词均内置于 [`src/reham/agent/wire.py`](src/reham/agent/wire.py)（`INSTRUCTIONS_UNLIMITED` 与 `INSTRUCTIONS_SELF_REPORT`，全文见 [docs/ROBOLAB_EVAL_PROMPTS.md](docs/ROBOLAB_EVAL_PROMPTS.md)），采用 **28 行零策略偏置纯 API 与硬件机制说明书**（`mechanism notes, not advice`，仅定义坐标系、夹爪标定、DSL 语法与反馈字段，将感知与操作方法选择权完全交给模型根据观测自主决定）：

- **方式一：`self_report`（`--eval-mode self_report`，`s ∈ {"exec", "meas", "done", "block"}`）**：
  ```text
  s=done requests completion (reviewed after settling via finish_settle_review). s=block means no useful recovery remains. Both have empty meas and ops.
  ```

- **方式二：`unlimited`（`--eval-mode unlimited`，默认，`s ∈ {"exec", "meas"}`）**：
  ```text
  There is no early done or block exit: the environment automatically detects completion once all required task conditions hold steadily, so keep working until the environment terminates or step budget runs out. Once all task conditions hold steadily (with placed objects released and clear of the hand, or a lifted target clear of its support), the simulator ends the episode automatically.
  ```

---

## 快速开始与评测命令

### 1. 链接外部仿真器与权重并执行离线环境自检

```bash
python3 scripts/link_runtime.py --help
python3 run.py robolab --check
python3 run.py libero --check
```

### 2. 离线回归测试

```bash
python3 scripts/test.py --only panda
python3 scripts/test.py --only droid --gpu 0
```

### 3. 多卡并行 RoboLab-120 全量评测（支持两种模式）

```bash
# 默认 Unlimited 模式（仅环境判定 success 或时间/步数耗尽时结束）
.venv-droid/bin/python scripts/run_robolab.py \
  --suite suites/robolab/robolab120.txt \
  --eval-mode unlimited \
  --gpus 0,1,2,3 --seed 0 --video-mode sensor \
  --out runs/robolab120_unlimited_seed0

# Self-report 模式（允许机器人主动报 s=done / s=block）
.venv-droid/bin/python scripts/run_robolab.py \
  --suite suites/robolab/robolab120.txt \
  --eval-mode self_report \
  --gpus 0,1,2,3 --seed 0 --video-mode sensor \
  --out runs/robolab120_self_report_seed0
```

---

## 开源许可

源码基于 [MIT License](LICENSE) 开源；`assets/droid_robot_geometry.npz` 预计算机器人几何资产派生自 NVlabs/RoboLab USD 资产，遵循 [CC BY-NC-SA 4.0](assets/LICENSE)，详细资产来源说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#来源与资产-provenance--licenses)。
