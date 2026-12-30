"""Side-effect-free 3D axis pose construction, IK/clearance check, and single-leg motion preview."""
from __future__ import annotations

from collections import Counter
from copy import copy, deepcopy
import math
from types import MethodType, SimpleNamespace
from weakref import proxy

import numpy as np

from reham.contracts import OrientationFreedom
from reham.execution.motion import Planner
from reham.geometry import angle_between, mat_to_quat_wxyz, quat_wxyz_to_mat, rot_err

POSE_QUERY_KINDS = frozenset({"pose_from_axes", "check_pose", "preview"})

_PROFILES = {
    "transit": {"max_translation_m": 1.0, "max_rotation_rad": 3.15},
    "contact": {"max_translation_m": 0.08, "max_rotation_rad": 0.50},
}
_CONTACT_TRACK_ERR_M = 0.015
_CONTACT_TRACK_ERR_RAD = 0.12


def hand_axes_and_quat_wxyz(approach, jaw) -> tuple[list[float], list[float], list[float]]:
    """Construct right-handed hand quaternion (w,x,y,z) from world approach (+Z_hand) and jaw (+Y_hand)."""
    a = np.asarray(approach, dtype=float).reshape(3)
    j = np.asarray(jaw, dtype=float).reshape(3)
    if not (np.isfinite(a).all() and np.isfinite(j).all()):
        raise ValueError("approach and jaw axes must be finite 3-vectors")
    na = float(np.linalg.norm(a))
    nj = float(np.linalg.norm(j))
    if na < 1e-6 or nj < 1e-6:
        raise ValueError("approach and jaw axes must be non-zero")
    z = a / na
    y_raw = j / nj
    y_orth = y_raw - z * float(np.dot(y_raw, z))
    ny = float(np.linalg.norm(y_orth))
    if ny < 0.02:
        raise ValueError("approach and jaw axes are nearly collinear; choose a jaw axis perpendicular to approach")
    y = y_orth / ny
    x = np.cross(y, z)
    r_hand = np.column_stack((x, y, z))
    q = mat_to_quat_wxyz(r_hand)
    q = q / np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return [float(v) for v in q], [float(v) for v in z], [float(v) for v in y]


def hand_quat_from_axes(approach, jaw) -> list[float]:
    return hand_axes_and_quat_wxyz(approach, jaw)[0]


def _slerp_matrices(r0: np.ndarray, r1: np.ndarray, ts: np.ndarray) -> np.ndarray:
    rv = rot_err(r1, r0)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-10:
        return np.broadcast_to(r0, (len(ts), 3, 3)).copy()
    axis = rv / ang
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    angles = ts * ang
    s = np.sin(angles)[:, None, None]
    c = np.cos(angles)[:, None, None]
    rot_steps = np.eye(3)[None] + s * k[None] + (1.0 - c) * (k @ k)[None]
    return np.einsum("nij,jk->nik", rot_steps, r0)


def _joint_margins(rm, q_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = rm.limits[:7, 0], rm.limits[:7, 1]
    m = np.minimum(q_batch[:, :7] - lo[None, :], hi[None, :] - q_batch[:, :7])
    return m.min(axis=1), m.argmin(axis=1) + 1


class _ModelRobotState:
    """Virtual robot state with zero actuator authority (cannot step simulator)."""

    def __init__(self, rb, rm):
        self.model = rm
        self._real_rb = rb
        self.joints = np.asarray(rb.q(), dtype=float).copy()
        self.grip_cmd = getattr(rb, "grip_cmd", -1)
        self.steps = int(getattr(rb, "steps", 0))
        self.dt_s = float(getattr(rb, "dt_s", 1.0 / 15.0))
        self.max_steps = getattr(rb, "max_steps", None)
        self.posture = np.asarray(getattr(rb, "posture", self.joints[:7]), dtype=float).copy()
        self._orig_q = self.joints.copy()
        self._orig_gap = float(rb.finger_opening()) if callable(getattr(rb, "finger_opening", None)) else 0.08
        for helper in ("open_hold", "open_knuckles", "carry_hold", "robot_surface_world"):
            if hasattr(rb, helper):
                setattr(self, helper, getattr(rb, helper))

    def q(self):
        return self.joints.copy()

    def joint_vel(self):
        return np.zeros_like(self.joints)

    def eef_pose(self):
        rot, pos = self.model.site_pose(self.joints[None])
        return rot[0], pos[0]

    def measured_opening(self, q=None):
        arr = self.joints if q is None else np.asarray(q, dtype=float)
        real_fn = getattr(self._real_rb, "measured_opening", None)
        if callable(real_fn):
            return float(real_fn(arr))
        if len(arr) >= 9:
            pad_off = float(getattr(self.model, "_pad_offset", 0.0))
            return float(arr[7] - arr[8] + 2.0 * pad_off)
        return self._orig_gap

    def finger_opening(self):
        if np.array_equal(self.joints, self._orig_q):
            return self._orig_gap
        return self.measured_opening(self.joints)

    def wrench(self):
        real_w = getattr(self._real_rb, "wrench", None)
        if callable(real_w) and np.array_equal(self.joints, self._orig_q):
            return real_w()
        return np.zeros(3, dtype=float), np.zeros(3, dtype=float)


def _get_preview_trace_service(tm):
    h = tm.h
    cached = getattr(h, "_readonly_preview_svc", None)
    if cached is not None:
        return cached
    if getattr(tm, "log_dir", None) is None and not tm.svc_cfg.get("dump_replay"):
        return tm.svc
    from traceplan.service import TraceService
    cfg = dict(tm.svc_cfg, dump_replay=False)
    svc = TraceService(cfg, log_dir=None)
    h._readonly_preview_svc = svc
    return svc


def _clone_scene_map(scene, *, full: bool):
    """Clone SceneMap arrays without invoking deepcopy on CUDA Stream/Event objects in device_esdf."""
    sc = copy(scene)
    for attr in ("label", "shadow"):
        val = getattr(scene, attr, None)
        if isinstance(val, np.ndarray):
            setattr(sc, attr, val.copy())
    if full:
        for attr in ("state", "inferred", "skin", "seen", "seen_clear", "prior_free", "_hits", "cloud"):
            val = getattr(scene, attr, None)
            if isinstance(val, np.ndarray):
                setattr(sc, attr, val.copy())
        if hasattr(scene, "_chunks") and isinstance(scene._chunks, list):
            sc._chunks = [c.copy() if isinstance(c, np.ndarray) else copy(c) for c in scene._chunks]
    sc._cache = {}
    return sc


def _make_readonly_snapshot(h):
    """Clone mutable planning state so preview/check cannot mutate live maps, RNGs, logs, or steps."""
    motion = getattr(h, "motion", None)
    rm = getattr(h, "rm", None) or h.rb.model
    v = copy(h)
    v.rm = rm
    v.rb = _ModelRobotState(h.rb, rm)
    v.ex = v.recorder = v._drop_check = v._snap_cache = None
    v.log = lambda *a, **kw: None
    v._tick = lambda *a, **kw: None
    v.timing = {}
    v.objects = h.objects.copy() if hasattr(h, "objects") and isinstance(h.objects, dict) else {}
    v.id_map = h.id_map.copy() if hasattr(h, "id_map") and isinstance(h.id_map, dict) else {}
    v.carve_robot = lambda: None
    v.cur_stage = deepcopy(getattr(h, "cur_stage", None))
    v.dropped_terms = list(getattr(h, "dropped_terms", ()))

    scene = getattr(h, "scene", None)
    closing_unattached = (
        motion is not None
        and getattr(motion, "gripper_command", "open") == "close"
        and getattr(h, "held", None) is None
    )
    if scene is not None:
        v.scene = _clone_scene_map(scene, full=closing_unattached)

    checker = getattr(h, "checker", None)
    if checker is not None:
        v.checker = copy(checker)
        v.checker.scene = v.scene
        v.checker.objects = v.objects
        if hasattr(checker, "near") and checker.near is not None:
            v.checker.near = copy(checker.near)
            v.checker.near.objects = v.objects
            v.checker.near._get_scene = lambda sc=v.scene: sc
        v.checker.boxes = getattr(checker, "boxes", ())
        v.checker.attached = getattr(checker, "attached", None)
        orig_rng = getattr(getattr(h, "planner", None), "rng", None)
        v.planner = Planner(v.checker, rng=deepcopy(orig_rng) if orig_rng is not None else np.random.default_rng(0))

    if motion is not None:
        m = copy(motion)
        m.h, m.rb = proxy(v), v.rb
        if hasattr(motion, "frames") and motion.frames is not None:
            m.frames = tuple(copy(fr) for fr in motion.frames)
            for fr in m.frames:
                if hasattr(fr, "meta") and isinstance(fr.meta, dict):
                    fr.meta = fr.meta.copy()
        if hasattr(motion, "_thin_run"):
            m._thin_run = deepcopy(motion._thin_run)
        m._refresh = lambda: None
        m._stabilize_grip = lambda: None
        v.motion = m

    tm = getattr(h, "tm", None)
    if tm is not None:
        tm_v = copy(tm)
        tm_v.h = proxy(v)
        tm_v._svc = _get_preview_trace_service(tm)
        tm_v.log_dir = None
        tm_v._ik_cache = {}
        tm_v._box_snapshot = None
        tm_v.wall_ms = []
        tm_v.counts = {"results": Counter(), "reactions": Counter(), "stops": Counter(), "executions": 0}
        tm_v.true_scene_hook = None
        tm_v._preview_req = None
        tm_v._preview_resp = None

        orig_plan = tm.plan.__func__

        def _preview_plan(self_tm, req, snap, finger):
            resp = orig_plan(self_tm, req, snap, finger)
            self_tm._preview_req = req
            self_tm._preview_resp = resp
            return resp

        def _preview_execute(self_tm, req, resp, snap, grip, finger):
            self_tm._preview_req = req
            self_tm._preview_resp = resp
            if getattr(resp, "timed", None) is not None and len(resp.timed.q):
                v.rb.joints[:7] = np.asarray(resp.timed.q[-1], dtype=float)[:7].copy()
            return SimpleNamespace(status="done")

        tm_v.plan = MethodType(_preview_plan, tm_v)
        tm_v.execute = MethodType(_preview_execute, tm_v)
        tm_v.record_plan = lambda *a, **kw: None
        tm_v.record_flight = lambda *a, **kw: None
        tm_v.record_interruption = lambda *a, **kw: None
        tm_v.record_execution = lambda *a, **kw: None
        v.tm = tm_v

    return v


def _finger_scalar(rb) -> float:
    q = np.asarray(rb.q(), dtype=float)
    if len(q) >= 9:
        return float(np.clip((q[7] - q[8]) * 0.5, -0.005, 0.04))
    if callable(getattr(rb, "finger_opening", None)):
        return float(np.clip(rb.finger_opening() * 0.5, 0.0, 0.04))
    return 0.04


def solve_best_ik(rm, r_site: np.ndarray, xyz: np.ndarray, q_ref: np.ndarray, finger: float) -> dict:
    """Deterministic multi-seed DLS IK with joint-limit margin tie-breaking."""
    q_ref = np.asarray(q_ref, dtype=float)[:7]
    lo, hi = rm.limits[:7, 0], rm.limits[:7, 1]
    mid = 0.5 * (lo + hi)
    seed_list = [q_ref]
    init_q7 = getattr(rm, "init_q7", None)
    if init_q7 is not None:
        seed_list.append(np.asarray(init_q7, dtype=float)[:7])
    seed_list.append(mid)
    local_rng = np.random.default_rng(17)
    lo_in = np.minimum(lo + 0.04, mid)
    hi_in = np.maximum(hi - 0.04, mid)
    for delta in local_rng.normal(0.0, 0.30, (5, 7)):
        seed_list.append(np.clip(q_ref + delta, lo_in, hi_in))
    seeds = np.asarray(seed_list, dtype=float)

    q_sols, ok, ep, er = rm.ik(r_site, xyz, seeds, q_rest=q_ref, iters=90, limit_margin=0.0, finger=finger)
    margins, joints = _joint_margins(rm, q_sols)
    valid = ok & (margins >= 0.0)
    # Prefer reachable solutions with >= 0.015 rad joint margin and small joint displacement from q_ref.
    disp = np.max(np.abs(q_sols - q_ref[None, :]), axis=1)
    tight_penalty = np.where(margins < 0.015, 2.0 * (0.015 - margins), 0.0)
    cost = np.where(valid, disp + tight_penalty, 100.0 + ep + 0.1 * er + np.maximum(0.0, -margins))
    best = int(np.argmin(cost))
    is_ok = bool(valid[best])
    return {
        "reachable": is_ok,
        "q": q_sols[best].copy() if is_ok else None,
        "error_m": float(ep[best]),
        "error_rad": float(er[best]),
        "margin_rad": float(margins[best]),
        "limiting_joint": int(joints[best]),
    }


def check_endpoint_pose(h, protocol, xyz_m, quat_wxyz, profile: str = "transit") -> dict:
    """Solve IK and evaluate static arm/palm/finger/payload/self clearances without side effects."""
    rm = getattr(h, "rm", None) or protocol.model
    xyz = np.asarray(xyz_m, dtype=float).reshape(3)
    quat = np.asarray(quat_wxyz, dtype=float).reshape(4)
    quat = quat / np.linalg.norm(quat)
    r_site = protocol.site_rotation(quat)
    q_ref = np.asarray(protocol.rb.q(), dtype=float)[:7]
    finger = _finger_scalar(protocol.rb)

    ik = solve_best_ik(rm, r_site, xyz, q_ref, finger)
    result = {
        "xyz_m": xyz.tolist(),
        "quaternion_wxyz": quat.tolist(),
        "profile": profile,
        "reachable": ik["reachable"],
        "error_m": ik["error_m"],
        "error_rad": ik["error_rad"],
        "margin_rad": ik["margin_rad"],
        "limiting_joint": ik["limiting_joint"],
        "endpoint_ok": False,
        "arm_palm_ok": False,
        "clearance_m": None,
        "self_pair": None,
        "payload": None,
    }
    if not ik["reachable"]:
        return result

    q_sol = ik["q"][None, :]
    checker = getattr(h, "checker", None)
    motion = getattr(h, "motion", None)
    eval_h = h
    modeled = True
    if checker is not None and motion is not None and getattr(motion, "gripper_command", "open") == "close" and getattr(h, "held", None) is None:
        eval_h = _make_readonly_snapshot(h)
        if callable(getattr(eval_h.motion, "_attach", None)):
            modeled = bool(eval_h.motion._attach(getattr(motion, "grasp_name", None)))
        checker = eval_h.checker

    payload_state = (
        "attached"
        if (checker is not None and getattr(checker, "attached", None) is not None)
        else ("none" if modeled else "unobserved")
    )
    clear_row: dict[str, float] = {}
    if checker is not None:
        gaps = checker.clearance(q_sol, finger=finger, unknown=False)
        clear_row.update({k: float(v[0]) for k, v in gaps.items()})

    self_ok = True
    self_pair = None
    self_guard = getattr(motion, "self_guard", None) if motion is not None else None
    if self_guard is not None and callable(getattr(self_guard, "distance_many", None)):
        ds, pairs = self_guard.distance_many(rm.full_q(q_sol, finger), cap=0.06)
        clear_row["self"] = float(ds[0])
        self_pair = self_guard.pair_name(pairs[0])
        self_ok = float(ds[0]) >= 0.004
    elif callable(getattr(rm, "self_collision", None)):
        in_self = bool(np.asarray(rm.self_collision(q_sol)).ravel()[0])
        self_ok = not in_self

    arm_palm_keys = ("arm", "palm", "plane_arm", "plane_palm", "payload", "plane_payload")
    arm_palm_vals = [clear_row[k] for k in arm_palm_keys if k in clear_row]
    arm_palm_clear = all(v >= 0.0 for v in arm_palm_vals)
    all_clear = all(v >= 0.0 for k, v in clear_row.items() if k != "self")
    arm_palm_ok = bool(modeled and ik["margin_rad"] >= 0.0 and arm_palm_clear and self_ok)
    if profile == "contact":
        plane_finger_ok = clear_row.get("plane_finger", 1.0) >= -0.002
        endpoint_ok = bool(arm_palm_ok and plane_finger_ok)
    else:
        endpoint_ok = bool(modeled and ik["margin_rad"] >= 0.0 and all_clear and self_ok)

    result.update(
        endpoint_ok=endpoint_ok,
        arm_palm_ok=arm_palm_ok,
        clearance_m=clear_row or None,
        self_pair=self_pair,
        payload=payload_state,
    )
    return result


def _trace_witnesses(v, resp) -> list[dict]:
    hits = []
    nearest_fn = getattr(v, "nearest_obstacle", None)

    def add(stage, body, at, fraction, *, clearance_m=None, short_m=None, obstacle=None):
        obs = obstacle
        if obs is None and at is not None and callable(nearest_fn):
            near = nearest_fn(np.asarray(at, dtype=float)[None]) or {}
            obs = near.get("object")
        row = {"stage": stage, "body": body}
        if obs is not None:
            row["obstacle"] = obs
        if fraction is not None:
            row["fraction"] = float(fraction)
        if at is not None:
            row["at_xyz_m"] = np.asarray(at, dtype=float).reshape(3).tolist()
        if clearance_m is not None:
            row["clearance_m"] = float(clearance_m)
        if short_m is not None:
            row["short_m"] = float(short_m)
        if row not in hits:
            hits.append(row)

    st = resp.stats or {}
    arm = st.get("arm") or {}
    detail = arm.get("detail") or {}
    if arm.get("reason") == "arm_clearance":
        add("arm", "arm", detail.get("at"), arm.get("at_t"), clearance_m=detail.get("clearance"),
            obstacle="table" if detail.get("plane") else None)
    elif arm.get("reason") == "self_collision":
        add("arm", detail.get("pair", "arm"), None, arm.get("at_t"), clearance_m=detail.get("d"), obstacle="self")

    for row in resp.report or ():
        if row.get("role") == "prefer" or row.get("max_violation", 0) <= 1 or "at" not in row:
            continue
        parts = str(row.get("term", "path_hand")).split("_")
        body = parts[1] if len(parts) > 1 else parts[0]
        obs = {"plane": "table", "known": "unobserved_space"}.get(parts[0])
        add("path", body, row["at"], row.get("at_t"),
            short_m=float(row.get("r_max", 0.0)) - float(row.get("sigma", 0.0)), obstacle=obs)

    for row in st.get("ends_dropped") or ():
        if row.get("why") == "blocked":
            add("end", row.get("group", "hand"), row.get("at"), 1.0, clearance_m=row.get("clearance"))

    return hits[:3]


def _preview_contact_leg(v, protocol, r_goal: np.ndarray, p_goal: np.ndarray) -> dict:
    rb, rm = v.rb, v.rm
    motion = getattr(v, "motion", None)
    r0, p0 = rb.eef_pose()
    dist = float(np.linalg.norm(p_goal - p0))
    ang = float(angle_between(r_goal, r0))
    relay = getattr(motion, "_standoff_relay", None) if motion is not None else None
    relayed = relay is not None and callable(getattr(relay, "accepts", None)) and relay.accepts(p_goal, p0)
    if (not relayed and dist > _PROFILES["contact"]["max_translation_m"] + 1e-9) or (
        ang > _PROFILES["contact"]["max_rotation_rad"] + 1e-9
    ):
        return {
            "profile": "contact",
            "mode": "envelope",
            "plan_ok": False,
            "certified": False,
            "reason": "target_exceeds_profile_envelope",
            "estimated_steps": None,
            "end_pose_wxyz": None,
            "standoff_m": 0.0,
            "witnesses": [],
        }

    n = max(1, int(np.ceil(max(dist / 0.005, ang / 0.10))))
    ts = np.linspace(0.0, 1.0, n + 1)
    p_path = np.linspace(p0, p_goal, len(ts))
    r_path = _slerp_matrices(r0, r_goal, ts)
    q0 = rb.q()
    finger = _finger_scalar(rb)
    cm = getattr(v, "cm", None)
    if cm is not None and callable(getattr(cm, "rollout", None)):
        q_roll, ep, er = cm.rollout(q0[:7], r_path, p_path, np.tile(q0[:7], (len(ts), 1)))
    else:
        q_roll = np.zeros((len(ts), 7), dtype=float)
        ep = np.zeros(len(ts), dtype=float)
        er = np.zeros(len(ts), dtype=float)
        q_cur = q0[:7].copy()
        for k in range(len(ts)):
            qk, _, epk, erk = rm.ik(r_path[k], p_path[k], q_cur[None, :], q_rest=q_cur, iters=32, limit_margin=0.0, finger=finger)
            q_roll[k], ep[k], er[k] = qk[0], epk[0], erk[0]
            q_cur = qk[0]

    margins, joints = _joint_margins(rm, q_roll)
    self_guard = getattr(motion, "self_guard", None) if motion is not None else None
    ds = pairs = None
    if self_guard is not None and callable(getattr(self_guard, "distance_many", None)):
        ds, pairs = self_guard.distance_many(rm.full_q(q_roll, finger), cap=0.02)

    has_contact_obs = (
        motion is not None
        and getattr(v, "checker", None) is not None
        and callable(getattr(motion, "_contact_checker", None))
        and callable(getattr(motion, "_contact_clearances", None))
        and callable(getattr(motion, "_contact_obstacle", None))
    )
    if has_contact_obs:
        checker = motion._contact_checker()
        exclude = (v.held,) if getattr(v, "held", None) is not None else ()
        prev_c = start_c = motion._contact_clearances(checker, exclude, q0[:7], finger)

    for k in range(1, len(ts)):
        if ep[k] > _CONTACT_TRACK_ERR_M or er[k] > _CONTACT_TRACK_ERR_RAD:
            return {
                "profile": "contact",
                "mode": "contact_estimate",
                "plan_ok": False,
                "certified": False,
                "reason": "tracking_error",
                "estimated_steps": None,
                "fraction": float(ts[k]),
                "error_m": float(ep[k]),
                "error_rad": float(er[k]),
                "witnesses": [],
            }
        if margins[k] < 0.001:
            return {
                "profile": "contact",
                "mode": "contact_estimate",
                "plan_ok": False,
                "certified": False,
                "reason": "joint_limit",
                "estimated_steps": None,
                "fraction": float(ts[k]),
                "limiting_joint": int(joints[k]),
                "margin_rad": float(margins[k]),
                "witnesses": [],
            }
        if ds is not None and float(ds[k]) < 0.004:
            pair = self_guard.distance(rm.full_q(q_roll[k][None, :], finger)[0])
            return {
                "profile": "contact",
                "mode": "contact_estimate",
                "plan_ok": False,
                "certified": False,
                "reason": "self_collision",
                "estimated_steps": None,
                "witnesses": [{
                    "stage": "contact",
                    "body": self_guard.pair_name(pairs[k]),
                    "obstacle": "self",
                    "fraction": float(ts[k]),
                    "at_xyz_m": np.asarray(pair.pa, dtype=float).tolist(),
                    "clearance_m": float(ds[k]),
                }],
            }
        if has_contact_obs:
            cur_c = motion._contact_clearances(checker, exclude, q_roll[k], finger)
            hit = motion._contact_obstacle(checker, exclude, cur_c, start_c, prev_c, p_path[k])
            if hit:
                return {
                    "profile": "contact",
                    "mode": "contact_estimate",
                    "plan_ok": False,
                    "certified": False,
                    "reason": "obstacle_clearance",
                    "estimated_steps": None,
                    "witnesses": [{
                        "stage": "contact",
                        "body": hit.get("body", "hand"),
                        "obstacle": hit.get("obstacle"),
                        "fraction": float(ts[k]),
                        "at_xyz_m": hit.get("body_point_xyz_m"),
                        "clearance_m": hit.get("clearance_m"),
                    }],
                }
            prev_c = cur_c

    r_end, p_end = rm.site_pose(rm.full_q(q_roll[-1][None, :], finger))
    return {
        "profile": "contact",
        "mode": "contact_estimate",
        "plan_ok": True,
        "certified": False,
        "reason": "ok",
        "estimated_steps": int(n),
        "end_pose_wxyz": protocol.pose_wxyz(r_end[0], p_end[0]),
        "standoff_m": 0.0,
        "witnesses": [],
    }


def preview_single_leg(
    h,
    protocol,
    xyz_m,
    quat_wxyz,
    profile: str = "transit",
    freedom: OrientationFreedom | None = None,
    obj_name: str | None = None,
) -> dict:
    """Preview one transit or contact leg from current state on a read-only snapshot (0 physical steps)."""
    xyz = np.asarray(xyz_m, dtype=float).reshape(3)
    quat = np.asarray(quat_wxyz, dtype=float).reshape(4)
    quat = quat / np.linalg.norm(quat)
    r_goal = protocol.site_rotation(quat)

    # Fallback when called against a bare mock harness without a full TraceSession/motion stack.
    if getattr(h, "motion", None) is None or (profile == "transit" and getattr(h, "tm", None) is None):
        ep_check = check_endpoint_pose(h, protocol, xyz, quat, profile=profile)
        ok = bool(ep_check["reachable"] and ep_check["endpoint_ok"])
        return {
            "xyz_m": xyz.tolist(),
            "quaternion_wxyz": quat.tolist(),
            "profile": profile,
            "mode": "endpoint_only",
            "reachable": ep_check["reachable"],
            "plan_ok": ok,
            "certified": False,
            "reason": "ok" if ok else ("no_arm_posture" if not ep_check["reachable"] else "endpoint_blocked"),
            "estimated_steps": None,
            "end_pose_wxyz": protocol.pose_wxyz(r_goal, xyz) if ok else None,
            "standoff_m": 0.0,
            "margin_rad": ep_check["margin_rad"],
            "limiting_joint": ep_check["limiting_joint"],
            "witnesses": [],
        }

    tm = getattr(h, "tm", None)
    dev_str = str(tm.svc_cfg.get("device", "cpu")) if tm is not None else "cpu"
    saved_np = np.random.get_state()
    torch_mod = None
    fork_devices = []
    if dev_str.startswith("cuda"):
        import torch as torch_mod
        if torch_mod.cuda.is_available():
            idx = int(dev_str.split(":")[1]) if ":" in dev_str else torch_mod.cuda.current_device()
            fork_devices = [idx]
    else:
        try:
            import torch as torch_mod
        except ImportError:
            torch_mod = None

    def _run_on_snapshot():
        v = _make_readonly_snapshot(h)
        r0, p0 = v.rb.eef_pose()
        dist = float(np.linalg.norm(xyz - p0))
        ang = float(angle_between(r_goal, r0))
        if profile == "contact":
            out = _preview_contact_leg(v, protocol, r_goal, xyz)
            out["xyz_m"] = xyz.tolist()
            out["quaternion_wxyz"] = quat.tolist()
            return out

        if dist > _PROFILES["transit"]["max_translation_m"] + 1e-9 or ang > _PROFILES["transit"]["max_rotation_rad"] + 1e-9:
            return {
                "xyz_m": xyz.tolist(),
                "quaternion_wxyz": quat.tolist(),
                "profile": "transit",
                "mode": "envelope",
                "plan_ok": False,
                "certified": False,
                "reason": "target_exceeds_profile_envelope",
                "estimated_steps": None,
                "end_pose_wxyz": None,
                "standoff_m": 0.0,
                "witnesses": [],
            }

        eff_freedom = freedom if freedom is not None else OrientationFreedom(mode="exact")
        v.motion._active_goal_freedoms = {0: eff_freedom}
        try:
            ok, reason, detail = v.motion._transit([(0, r_goal, xyz)], obj_name)
        finally:
            v.motion._active_goal_freedoms = {}

        resp = getattr(v.tm, "_preview_resp", None)
        out = {
            "xyz_m": xyz.tolist(),
            "quaternion_wxyz": quat.tolist(),
            "profile": "transit",
            "mode": "trace",
            "plan_ok": bool(ok),
            "certified": bool(ok),
            "reason": "ok" if ok else str(reason),
            "estimated_steps": None,
            "end_pose_wxyz": None,
            "standoff_m": None,
            "witnesses": [],
        }
        if resp is not None:
            st = resp.stats or {}
            out["stage"] = st.get("stage")
            if ok and getattr(resp, "timed", None) is not None:
                timed = resp.timed
                out["estimated_steps"] = int(len(timed.t))
                out["standoff_m"] = float(resp.standoff or 0.0)
                out["end_pose_wxyz"] = protocol.pose_wxyz(resp.end_R, resp.end_p)
                if isinstance(detail, dict) and "manifold_relaxed_deg" in detail:
                    out["manifold_relaxed_deg"] = detail["manifold_relaxed_deg"]
            elif not ok:
                out["why"] = v.tm.why(resp)
                out["witnesses"] = _trace_witnesses(v, resp)
        return out

    try:
        if torch_mod is not None:
            with torch_mod.random.fork_rng(devices=fork_devices):
                return _run_on_snapshot()
        return _run_on_snapshot()
    finally:
        np.random.set_state(saved_np)


def evaluate_pose_query(h, protocol, request: dict, active_anchors: dict) -> dict:
    """Dispatch one read-only planning/geometry query without advancing physical robot steps."""
    kind = request["kind"]
    ident = request["id"]
    frame_id = request["frame_id"]
    base = {"id": ident, "kind": kind, "view": None, "frame_id": frame_id, "read_only": True}

    anchor_id = request.get("anchor_id")
    if anchor_id is not None:
        anchor_rec = active_anchors.get(anchor_id)
        if anchor_rec is None or "xyz_m" not in anchor_rec:
            return {
                **base,
                "status": "unavailable",
                "anchor_id": anchor_id,
                "reason": f"anchor {anchor_id!r} measurement unavailable",
            }
        xyz = (np.asarray(anchor_rec["xyz_m"], dtype=float) + np.asarray(request["offset_xyz_m"], dtype=float)).tolist()
    else:
        xyz = list(request["xyz_m"])

    profile = request.get("profile") or "transit"
    try:
        if kind == "pose_from_axes":
            quat, app_unit, jaw_unit = hand_axes_and_quat_wxyz(request["approach"], request["jaw"])
            ep = check_endpoint_pose(h, protocol, xyz, quat, profile=profile)
            return {
                **base,
                "status": "ok",
                "approach_world": app_unit,
                "jaw_world": jaw_unit,
                **ep,
            }

        quat = request.get("quaternion_wxyz")
        if quat is None:
            quat = protocol.measured_pose()[3:7]

        if kind == "check_pose":
            ep = check_endpoint_pose(h, protocol, xyz, quat, profile=profile)
            return {**base, "status": "ok", **ep}

        if kind == "preview":
            freedom_raw = request.get("orientation_freedom")
            freedom = None
            if isinstance(freedom_raw, OrientationFreedom):
                freedom = freedom_raw
            elif isinstance(freedom_raw, dict):
                freedom = OrientationFreedom(
                    mode=freedom_raw.get("mode", "exact"),
                    yaw_half_range_rad=float(freedom_raw.get("yaw_half_range_rad", 0.0)),
                    orbit_half_range_rad=float(freedom_raw.get("orbit_half_range_rad", 0.0)),
                    upright_tilt_tol_rad=float(freedom_raw.get("upright_tilt_tol_rad", 0.1745)),
                )
            prev = preview_single_leg(
                h,
                protocol,
                xyz,
                quat,
                profile=profile,
                freedom=freedom,
                obj_name=request.get("object"),
            )
            return {**base, "status": "ok", **prev}

        return {**base, "status": "error", "reason": f"unknown pose query {kind!r}"}
    except (ValueError, TypeError, ArithmeticError) as exc:
        return {**base, "status": "error", "reason": str(exc)[:240]}
