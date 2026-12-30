# ReHAM v3

[中文](README_CN.md) · [RoboLab Eval Prompts (`unlimited` & `self_report`)](docs/ROBOLAB_EVAL_PROMPTS.md) · [Architecture](docs/ARCHITECTURE.md) · [License](LICENSE)

**ReHAM v3** pairs a foundation-model manipulation agent (`gpt-6.2-astra`) with calibrated 3-view RGB-D grounding (`multiview_geometry` + SAM 3.1), zero-bias **Pure API & Hardware Specification** prompting (`mechanism notes, not advice`), 3D axis orientation construction (`ax=approach:jaw`) with zero-step read-only kinematic/trajectory queries (`pose_from_axes`, `check_pose`, `preview`), manifold-relaxed whole-arm **TRACE** transit planning (`:yaw_free`, `:orbit`), and compliant inertial-aware contact control. All evaluations operate strictly on public robot sensors with zero simulator ground truth (`private_key_matches == 0`).

| Profile | Robot | Control Rate | Episode Budget | TRACE Budget |
| --- | --- | --- | --- | --- |
| [RoboLab-120](configs/robolab.json) | Franka DROID + Robotiq 2F-85 | 15 Hz | Official RoboLab task step budget | 10 s / request |
| [LIBERO10-Collision](configs/libero.json) | Franka Panda | 20 Hz | 50 model calls, 600 s | 2 s / request |

---

## RoboLab-120 Benchmark Results (`seed=0`, Single-Pass `Pass@1`, Pure Sensors, Zero GT)

We support and benchmark **both** official RoboLab termination protocols selectable via `--eval-mode` (see full verbatim prompts and JSON schemas in [docs/ROBOLAB_EVAL_PROMPTS.md](docs/ROBOLAB_EVAL_PROMPTS.md) and [`src/reham/agent/wire.py`](src/reham/agent/wire.py)):

1. **`self_report` (`--eval-mode self_report`)**: Agent explicitly reports `s="done"` (`finished`, gated by a settled `finish_settle_review`) or `s="block"` (`blocked`) when it judges the task is complete or unrecoverable.
2. **`unlimited` (`--eval-mode unlimited`, default)**: Early `done` / `block` exits are disabled (`s ∈ {"exec", "meas"}`); the agent continues perceiving, recovering, and verifying until the simulator environment terminates on `success` or the episode step / time budget is exhausted.

| Eval Mode (`--eval-mode`) | **SR** | **Score** | **Inference Time** *(ep succ / ep all · per query · per step)* | **Replan Delay** *(stop → next motion · exec-turn p50 · TRACE p50)* | Calls / Ep *(Total · Tokens)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`self_report`** (`finished` / `blocked`) | `78 / 120` (**65.00%**) | `0.7919` | `194.6 s` / `274.1 s` (`196.8 s` p50) · `7.48 s/call` · `309.8 ms/step` | `8.65 s` p50 (`11.82 s` mean) · — · TRACE `357.8 ms` | `17.7` (`2,125` · `22.65M`) |
| **`unlimited`** *(env `success` or budget, default)* | **`87 / 120` (72.50%)** | **`0.8313`** | `194.4 s` / `330.0 s` (`184.7 s` p50) · `6.37 s/call` · `337.3 ms/step` | **`7.66 s` p50** (`14.84 s` mean) · **`5.45 s`** · TRACE `349.0 ms` | `22.6` (`2,715` · `27.74M`) |

- **SR**: Official RoboLab-120 single-pass (`Pass@1`) task success rate (`seed=0`).
- **Score**: Official RoboLab-120 `Score(total)` mean across all 120 tasks (`[0, 1]`).
- **Inference Time**: Official RoboLab `policy_inference_s` wall-clock time spent inside `client.infer()` per episode (VLM + SAM 3.1 + multi-view 3D ranging + TRACE planning, excluding physics stepping and video encoding), alongside per-query VLM latency (`astra.latency_s`) and amortized per-step latency (`policy_inference_avg_ms`).
- **Replan Delay**: End-to-end wall-clock pause from entering an agentic replanning turn (`model_request` after a safeguard stop or checkpoint) until physical motion resumes, reported across full `s=meas` chains, single `s=exec` turns, and the local certifying TRACE planner median solve time (`solve_ms_p50`).

---

## Prompt Contract (`unlimited` vs `self_report`)

Both prompts in [`src/reham/agent/wire.py`](src/reham/agent/wire.py) (`INSTRUCTIONS_UNLIMITED` and `INSTRUCTIONS_SELF_REPORT`; full verbatim texts in [docs/ROBOLAB_EVAL_PROMPTS.md](docs/ROBOLAB_EVAL_PROMPTS.md)) use a concise **28-line Pure API & Hardware Mechanism Specification** (`mechanism notes, not advice` — documenting only coordinate axes, gripper calibration, DSL grammar, and feedback fields, with zero hand-crafted manipulation recipes so the VLM selects methods directly from observations):

- **Mode A — `self_report` (`--eval-mode self_report`, `s ∈ {"exec", "meas", "done", "block"}`)**:
  ```text
  s=done requests completion (reviewed after settling via finish_settle_review). s=block means no useful recovery remains. Both have empty meas and ops.
  ```

- **Mode B — `unlimited` (`--eval-mode unlimited`, default, `s ∈ {"exec", "meas"}`)**:
  ```text
  There is no early done or block exit: the environment automatically detects completion once all required task conditions hold steadily, so keep working until the environment terminates or step budget runs out. Once all task conditions hold steadily (with placed objects released and clear of the hand, or a lifted target clear of its support), the simulator ends the episode automatically.
  ```

---

## Quick Start & Evaluation

### 1. Link External Simulators, Checkpoints & Environments

External simulators (`RoboLab`, `Libero10-Collision`), SAM 3.1 weights (`sam3.1_multiplex.pt`), and Python virtual environments live outside this repository. Link and verify them via:

```bash
python3 scripts/link_runtime.py --help
python3 run.py robolab --check
python3 run.py libero --check
```

### 2. Offline Regression Tests

```bash
python3 scripts/test.py --only panda
python3 scripts/test.py --only droid --gpu 0
```

### 3. Multi-GPU RoboLab-120 Evaluation (Both Modes)

```bash
# Default: Unlimited mode (runs until env reports success or step/time budget exhausted)
.venv-droid/bin/python scripts/run_robolab.py \
  --suite suites/robolab/robolab120.txt \
  --eval-mode unlimited \
  --gpus 0,1,2,3 --seed 0 --video-mode sensor \
  --out runs/robolab120_unlimited_seed0

# Self-report mode (agent can report s=done / s=block)
.venv-droid/bin/python scripts/run_robolab.py \
  --suite suites/robolab/robolab120.txt \
  --eval-mode self_report \
  --gpus 0,1,2,3 --seed 0 --video-mode sensor \
  --out runs/robolab120_self_report_seed0
```

### 4. Single-Task Run

```bash
.venv-droid/bin/python run.py robolab \
  --task TakeMugsOffOfShelfTask --task-dirs benchmark \
  --eval-mode unlimited --num-runs 1 --seed 0 --headless --video-mode sensor \
  --output-folder-name runs/single_take_mugs
```

---

## License

Source code is licensed under the [MIT License](LICENSE). Precomputed DROID robot geometry in `assets/droid_robot_geometry.npz` is derived from NVlabs/RoboLab robot USD assets under [CC BY-NC-SA 4.0](assets/LICENSE); see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full provenance details.
