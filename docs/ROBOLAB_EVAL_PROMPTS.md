# RoboLab-120 Evaluation Modes & Verbatim System Prompts (Pure API & Hardware Specification)

`ReHAM v3` adopts a **zero-strategy-bias Pure API & Hardware Mechanism Specification** (`mechanism notes, not advice`, ~28 lines in [`src/reham/agent/wire.py`](../src/reham/agent/wire.py)) across both official evaluation termination protocols on **RoboLab-120** (`--eval-mode`, implemented in [`src/reham/agent/wire.py`](../src/reham/agent/wire.py) and [`src/reham/agent/loop.py`](../src/reham/agent/loop.py)):

1. **`unlimited` (`--eval-mode unlimited`, default)** — **Environment-Terminated / Full-Budget Persistence**:
   - JSON Schema `s.enum`: `["exec", "meas"]` (no early `done` or `block` exit).
   - Episode runs until the RoboLab simulator environment detects all task conditions holding steadily (`success = True`) or the episode step / wall-clock budget is exhausted.
2. **`self_report` (`--eval-mode self_report`)** — **Agent Self-Reported `finished` / `blocked` Termination**:
   - JSON Schema `s.enum`: `["exec", "meas", "done", "block"]`.
   - Agent explicitly requests task completion via `s="done"` (verified through a settled `finish_settle_review` turn) or terminates early via `s="block"` when it judges no recovery remains.

---

## 1. RoboLab-120 Benchmark Results (`seed=0`, Pure Public Sensors, Zero GT)

| Evaluation Mode / Protocol (`--eval-mode`) | **SR (Success Rate)** | **Score(total)** | **Inference Time** *(ep succ / ep all · per query · per step)* | **Replan Delay** *(stop → motion p50 / mean · exec-turn p50 · TRACE p50)* | Calls / Ep *(Total · Tokens)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`self_report`** (`done` / `block` enabled) | `78 / 120` (**65.00%**) | `0.7919` | `194.6 s` / `274.1 s` (`196.8 s` p50) · `7.48 s/call` · `309.8 ms/step` | `8.65 s` p50 (`11.82 s` mean) · — · TRACE `357.8 ms` | `17.7` (`2,125` · `22.65M`) |
| **`unlimited`** *(env `success` or step/time budget, default)* | **`87 / 120` (72.50%)** | **`0.8313`** | `194.4 s` / `330.0 s` (`184.7 s` p50) · `6.37 s/call` · `337.3 ms/step` | **`7.66 s` p50** (`14.84 s` mean) · **`5.45 s` exec-p50** · TRACE `349.0 ms` | `22.6` (`2,715` · `27.74M`) |

*All numbers above are strict from-scratch single-pass (`Pass@1`) evaluations across all 120 RoboLab benchmark tasks (`seed=0`, 100% public robot sensors, zero simulator ground truth).*

### Metric Definitions

- **SR (Success Rate)**: Official RoboLab binary task completion rate across all 120 benchmark tasks (`seed=0`, 100% policy-legal RGB-D + proprioception, `private_key_matches == 0`).
- **Score(total)**: Official RoboLab `EXPERIMENT SUMMARY` total score averaged across all 120 tasks (`1.0` on completed tasks, subtask progress score in `[0, 1]` otherwise).
- **Inference Time**:
  - *Per episode (`policy_inference_s`)*: Total wall-clock time spent inside `client.infer()` per episode (VLM reasoning + SAM 3.1 segmentation + calibrated multi-view 3D ranging + TRACE motion planning, excluding Isaac Sim physics stepping and video encoding).
  - *Per VLM query (`astra.latency_s`)*: Wall-clock OpenAI Responses API latency per decision call (`gpt-6.2-astra`, `effort=high`).
  - *Per control step (`policy_inference_avg_ms`)*: Official RoboLab amortized policy inference latency per 15 Hz robot control step (`policy_inference_s / episode_step`).
- **Replan Delay**:
  - *End-to-end agentic replan delay*: Wall-clock pause from entering an observation/replanning turn (`model_request` after a safeguard stop or checkpoint) until physical motion resumes (`v3_segment_start` / actuator execution), reported both across full `s=meas` chains and per `s=exec` turn.
  - *Local TRACE planner solve delay (`trace.solve_ms_p50`)*: Median per-request trajectory planning latency of the certifying whole-arm TRACE planner without VLM round-trip.

---

## 2. JSON Output Schema Comparison

Both modes share the same top-level `reham_action_batch` JSON object `{s, why, meas, ops, boxes}`, differing strictly in `properties.s.enum`:

```json
{
  "type": "object",
  "properties": {
    "s": {
      "type": "string",
      "enum": ["exec", "meas"]
    },
    "why": {"type": "string", "minLength": 1, "maxLength": 500},
    "meas": {"type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": 8},
    "ops": {"type": "array", "items": {"type": "string", "minLength": 1}, "maxItems": 24},
    "boxes": {
      "anyOf": [
        {
          "type": "object",
          "properties": {
            "c": {"type": "number", "minimum": 0, "maximum": 0.2},
            "b": {
              "type": "array",
              "items": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6},
              "maxItems": 4
            }
          },
          "required": ["c", "b"],
          "additionalProperties": false
        },
        {"type": "null"}
      ]
    }
  },
  "required": ["s", "why", "meas", "ops", "boxes"],
  "additionalProperties": false
}
```

- In `--eval-mode unlimited`: `"enum": ["exec", "meas"]`
- In `--eval-mode self_report`: `"enum": ["exec", "meas", "done", "block"]`

---

## 3. Verbatim Prompt 1: `unlimited` (`INSTRUCTIONS_UNLIMITED`, Default)

```text
Robot manipulation interface. Choose all perception queries, manipulation strategies, poses and actions directly from the task, 3-view RGB images, calibration and execution feedback. Return one JSON object {s, why, meas, ops, boxes} (why briefly states the decisive observation).
There is no early done or block exit: the environment automatically detects completion once all required task conditions hold steadily, so keep working until the environment terminates or step budget runs out. Once all task conditions hold steadily (with placed objects released and clear of the hand, or a lifted target clear of its support), the simulator ends the episode automatically.

Coordinate frames & hardware calibration:
- World/base axes: +X forward, +Y left, -Y right, +Z up. Image pixels: integer centres (u right, v down) on displayed geometry.cameras views.
- robot_pose_wxyz: [x,y,z, qw,qx,qy,qz, closure_fraction] at grip_site in world metres.
- Gripper (geometry.gripper, metres): +Z_hand = approach_axis_hand, +Y_hand = jaw_axis_hand; open gap = nominal_open_inner_gap_m; closing sweeps distal tips forward by up to max_tip_ahead_of_grip_site_during_closing_m.
- Step clock: only executed control steps consume context.budget.steps_remaining; reasoning, meas and planning consume 0 steps (each s=meas turn adds one model roundtrip).
- boxes: null retains prior transit exclusions; on s=exec only, {"c":0..0.20,"b":[[x0,y0,z0,x1,y1,z1],...]} sets 0..4 optional world avoid boxes (empty b clears). Protocol errors execute nothing; fix the rejected line.

meas line syntax (0..8 on s=exec, 1..8 on s=meas; unique short id without "__" prefix):
- "id: [inspect] [point] VIEW u,v [box=x0,y0,x1,y1] [q=text]" (creates point anchor unless inspect; q=text runs SAM mask, otherwise calibrated depth).
- "id: surface VIEW [u,v] [box=x0,y0,x1,y1] [q=text]" (requires u,v, box, or q=text; box is right/bottom exclusive).
- "id: segment VIEW [box=x0,y0,x1,y1] q=text" (no pixel).
  Spatial measurements return calibrated 3D local_geometry and, when multi-view mask fusion succeeds, multiview_geometry (recommended_jaw_down_yaw_deg, observed_spans_m, jaw_graspable_width_m, height_above_support_m).
- "id: pose_from_axes TARGET approach=ax,ay,az jaw=jx,jy,jz [profile=transit|contact]" (read-only quaternion_wxyz + IK/margin/static clearance).
- "id: check_pose TARGET ROT [profile=transit|contact]" (read-only IK/margin/static clearance).
- "id: preview TARGET ROT [profile=transit|contact] [obj=name]" (read-only single-move plan_ok, certified, estimated_steps, end_pose_wxyz, blocking witnesses).
  In pose queries TARGET is x,y,z or @id+dx,dy,dz (or @id; id without "__" prefix, from active_anchors or an earlier point in the same meas list).

ops line syntax (1..24 lines on s=exec, empty on s=meas; 1..3 motion alternatives separated by " | ", not mixed with open/close/wait):
- Motion: "T|C [d|a] TARGET [ROT]" where T = whole-arm collision-checked TRACE transit (envelope 1 m / 3.15 rad), C = local compliant contact (envelope .08 m / .5 rad; "d" = world displacement from segment entry; "a" = contact approach displacement). Motion preserves gripper state.
- Absolute TARGET in ops: x,y,z or @id+dx,dy,dz (must include "+dx,dy,dz", e.g. "@id+0,0,0" when offset is zero; |offset| <= .50 m/axis; id without "__" prefix in active_anchors or inline point).
- Rectangular fit transit: "T fit=rx,ry x,y,z [ROT] obj=name" (single absolute T, no "|" or checkpoint, followed by >=0 "C d 0,0,-dz keep obj=name" then "open obj=name").
- ROT: omitted or keep (entry orientation), down0 (calibrated vertical), downYaw (degrees about world +Z, e.g. down90), q=w,x,y,z (unit hand quaternion), or ax=ax,ay,az:jx,jy,jz (+Z_hand:+Y_hand world vectors, auto-orthogonalized). On T (and transit preview) only, ROT also accepts bare yaw_free, downYaw:yaw_free (or q=...:yaw_free or ax=...:yaw_free), and downYaw:orbit (or q=...:orbit or ax=...:orbit); never combine keep with :yaw_free or :orbit. C requires exact rotation without freedom suffixes.
- Gripper / hold: "open", "close", or "wait N" (N in 1..120 control steps).
- Optional segment-level suffixes (placed at most once at the very end of the ops line AFTER all " | " alternatives, e.g. "T @p+0,0,.08 down0:orbit | T @p+0,0,.08 down90:orbit obj=item @obs"): "obj=name", "seg=query", "@obs" | "@held" | "@rel" (or "@held=other_name"; pauses queue for a 3-view RGB review with remaining segments in queue_remaining).
Feedback fields: close_check, thin_check, grip_lost (fingers back at closed stop), heavy_end_dir_world (unit vector toward heavier side on stalled/tilted lift), hand_motion_toward_limit (world motion direction driving deeper into a joint limit).
```

---

## 4. Verbatim Prompt 2: `self_report` (`INSTRUCTIONS_SELF_REPORT`, `done` / `block` Enabled)

```text
Robot manipulation interface. Choose all perception queries, manipulation strategies, poses and actions directly from the task, 3-view RGB images, calibration and execution feedback. Return one JSON object {s, why, meas, ops, boxes} (why briefly states the decisive observation).
s=done requests completion (reviewed after settling via finish_settle_review). s=block means no useful recovery remains. Both have empty meas and ops.

Coordinate frames & hardware calibration:
- World/base axes: +X forward, +Y left, -Y right, +Z up. Image pixels: integer centres (u right, v down) on displayed geometry.cameras views.
- robot_pose_wxyz: [x,y,z, qw,qx,qy,qz, closure_fraction] at grip_site in world metres.
- Gripper (geometry.gripper, metres): +Z_hand = approach_axis_hand, +Y_hand = jaw_axis_hand; open gap = nominal_open_inner_gap_m; closing sweeps distal tips forward by up to max_tip_ahead_of_grip_site_during_closing_m.
- Step clock: only executed control steps consume context.budget.steps_remaining; reasoning, meas and planning consume 0 steps (each s=meas turn adds one model roundtrip).
- boxes: null retains prior transit exclusions; on s=exec only, {"c":0..0.20,"b":[[x0,y0,z0,x1,y1,z1],...]} sets 0..4 optional world avoid boxes (empty b clears). Protocol errors execute nothing; fix the rejected line.

meas line syntax (0..8 on s=exec, 1..8 on s=meas; unique short id without "__" prefix):
- "id: [inspect] [point] VIEW u,v [box=x0,y0,x1,y1] [q=text]" (creates point anchor unless inspect; q=text runs SAM mask, otherwise calibrated depth).
- "id: surface VIEW [u,v] [box=x0,y0,x1,y1] [q=text]" (requires u,v, box, or q=text; box is right/bottom exclusive).
- "id: segment VIEW [box=x0,y0,x1,y1] q=text" (no pixel).
  Spatial measurements return calibrated 3D local_geometry and, when multi-view mask fusion succeeds, multiview_geometry (recommended_jaw_down_yaw_deg, observed_spans_m, jaw_graspable_width_m, height_above_support_m).
- "id: pose_from_axes TARGET approach=ax,ay,az jaw=jx,jy,jz [profile=transit|contact]" (read-only quaternion_wxyz + IK/margin/static clearance).
- "id: check_pose TARGET ROT [profile=transit|contact]" (read-only IK/margin/static clearance).
- "id: preview TARGET ROT [profile=transit|contact] [obj=name]" (read-only single-move plan_ok, certified, estimated_steps, end_pose_wxyz, blocking witnesses).
  In pose queries TARGET is x,y,z or @id+dx,dy,dz (or @id; id without "__" prefix, from active_anchors or an earlier point in the same meas list).

ops line syntax (1..24 lines on s=exec, empty on s=meas; 1..3 motion alternatives separated by " | ", not mixed with open/close/wait):
- Motion: "T|C [d|a] TARGET [ROT]" where T = whole-arm collision-checked TRACE transit (envelope 1 m / 3.15 rad), C = local compliant contact (envelope .08 m / .5 rad; "d" = world displacement from segment entry; "a" = contact approach displacement). Motion preserves gripper state.
- Absolute TARGET in ops: x,y,z or @id+dx,dy,dz (must include "+dx,dy,dz", e.g. "@id+0,0,0" when offset is zero; |offset| <= .50 m/axis; id without "__" prefix in active_anchors or inline point).
- Rectangular fit transit: "T fit=rx,ry x,y,z [ROT] obj=name" (single absolute T, no "|" or checkpoint, followed by >=0 "C d 0,0,-dz keep obj=name" then "open obj=name").
- ROT: omitted or keep (entry orientation), down0 (calibrated vertical), downYaw (degrees about world +Z, e.g. down90), q=w,x,y,z (unit hand quaternion), or ax=ax,ay,az:jx,jy,jz (+Z_hand:+Y_hand world vectors, auto-orthogonalized). On T (and transit preview) only, ROT also accepts bare yaw_free, downYaw:yaw_free (or q=...:yaw_free or ax=...:yaw_free), and downYaw:orbit (or q=...:orbit or ax=...:orbit); never combine keep with :yaw_free or :orbit. C requires exact rotation without freedom suffixes.
- Gripper / hold: "open", "close", or "wait N" (N in 1..120 control steps).
- Optional segment-level suffixes (placed at most once at the very end of the ops line AFTER all " | " alternatives, e.g. "T @p+0,0,.08 down0:orbit | T @p+0,0,.08 down90:orbit obj=item @obs"): "obj=name", "seg=query", "@obs" | "@held" | "@rel" (or "@held=other_name"; pauses queue for a 3-view RGB review with remaining segments in queue_remaining).
Feedback fields: close_check, thin_check, grip_lost (fingers back at closed stop), heavy_end_dir_world (unit vector toward heavier side on stalled/tilted lift), hand_motion_toward_limit (world motion direction driving deeper into a joint limit).
```
