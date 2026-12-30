# ReHAM v3 Architecture & Execution Pipeline

**ReHAM v3** unifies foundation-model visual-physical reasoning with calibrated multi-view 3D RGB-D perception, zero-step kinematic/trajectory inspection, manifold-relaxed whole-arm **TRACE** motion planning, and compliant contact control across robot embodiments ([RoboLab DROID](../configs/robolab.json) and [LIBERO Panda](../configs/libero.json)) under strict sensor-only boundaries (`private_key_matches == 0`).

---

## 1. Environments & Robot Bindings

- **Profiles** ([`configs/`](../configs)): Define native Python interpreter, step ownership (`host` lockstep for Isaac Lab RoboLab at 15 Hz; `policy` for MuJoCo LIBERO at 20 Hz), control rate, and planning budgets.
- **Shared Session Factory** ([`create_session`](../src/reham/agent/session.py)): Binds robot-specific kinematics and actuators ([`robots/droid/binding.py`](../src/reham/robots/droid/binding.py) for Franka + Robotiq 2F-85; [`robots/panda/binding.py`](../src/reham/robots/panda/binding.py) for Franka Panda) to the shared perception, protocol, planning, and execution loop.
- **Sensor Validation** ([`benchmarks/robolab/camera.py`](../src/reham/benchmarks/robolab/camera.py)): Verifies 3-view frame synchronization and finite foreground depth before handing control to the policy, refreshing stale exposures on the same physics tick when needed.

---

## 2. Perception, Pure API Contract & Zero-Step Read-Only Queries

1. **Pure API & Hardware Specification** ([`agent/wire.py`](../src/reham/agent/wire.py) & [ROBOLAB_EVAL_PROMPTS.md](ROBOLAB_EVAL_PROMPTS.md)): Documents only coordinate axes, gripper geometry, DSL grammar, and feedback fields (`mechanism notes, not advice`), leaving perception queries and manipulation strategies entirely to the VLM from live 3-view RGB observations and execution feedback.
2. **Multi-View 3D Grounding** ([`perception/multiview_geometry.py`](../src/reham/perception/multiview_geometry.py) & [`agent/protocol.py`](../src/reham/agent/protocol.py)): Resolves `point`, `surface`, and `segment` queries on calibrated RGB-D frames (with optional SAM 3.1 segmentation `q=text`), fusing visible masks across views to report `recommended_jaw_down_yaw_deg`, `observed_spans_m`, `jaw_graspable_width_m`, and `height_above_support_m`.
3. **3D Axis Orientations & Zero-Step Pre-Checks** ([`execution/pose_query.py`](../src/reham/execution/pose_query.py)): Supports intuitive 3D hand orientation tokens `ax=ax,ay,az:jx,jy,jz` (`+Z_hand` approach, `+Y_hand` jaw axis) alongside `downYaw` and `q=w,x,y,z`, plus zero-step read-only `pose_from_axes`, `check_pose`, and `preview` queries in `meas`.

---

## 3. Whole-Arm TRACE Planning & Compliant Execution

1. **Manifold-Relaxed Whole-Arm TRACE** ([`execution/trace.py`](../src/reham/execution/trace.py), [`execution/manifold.py`](../src/reham/execution/manifold.py), [`traceplan/`](../src/traceplan)): Plans collision-certified whole-arm + payload trajectories over a ray-carved 3D RGB-D voxel map (`SceneMap`), supporting horizontal yaw relaxation (`:yaw_free`) for upright transport and pitch relaxation (`:orbit`) around the jaw axis for pre-grasp approach.
2. **Per-Tick Receipt Ledger & Safeguards** ([`execution/steps.py`](../src/reham/execution/steps.py), [`execution/guard.py`](../src/reham/execution/guard.py), [`execution/trajectory.py`](../src/reham/execution/trajectory.py)): Audits every issued actuator step against encoder receipts while monitoring scene clearance, self-collision, joint limits, finger sweep, and tracking tubes.
3. **Compliant Contact, Inertial Payload & Episode Loop** ([`execution/close_gate.py`](../src/reham/execution/close_gate.py), [`execution/held.py`](../src/reham/execution/held.py), [`agent/loop.py`](../src/reham/agent/loop.py)): Certifies thin/wide grasps, carves attached payload silhouettes in `SceneMap`, reports torque/center-of-mass hints (`heavy_end_dir_world`) and joint-limit escape directions (`hand_motion_toward_limit`), and guards zero-progress stagnation (`_handle_stagnation`).

---

## 来源与资产 (Provenance & Licenses)

External simulators (`third_party/RoboLab`, `third_party/Libero10-Collision`), SAM 3.1 weights (`artifacts/models/sam3.1_multiplex.pt`), and Python virtual environments (`.venv-droid`, `.venv-panda`) live outside the repository and are linked via [`scripts/link_runtime.py`](../scripts/link_runtime.py).

- Source code in `src/`, `scripts/`, and `tests/` is released under the [MIT License](../LICENSE) (see also [ROBOLAB_LICENSE](ROBOLAB_LICENSE) for `ReHAM_Robolab` lineage and [LIBERO_LICENSE](LIBERO_LICENSE) for LIBERO task initializations).
- `assets/droid_robot_geometry.npz` is derived from NVIDIA's Franka Panda + Robotiq 2F-85 USD assets (© 2026 NVIDIA Corporation) and redistributed under [CC BY-NC-SA 4.0](../assets/LICENSE).
