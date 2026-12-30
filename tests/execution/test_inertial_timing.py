"""Unit and integration tests for Block 3 load-adaptive inertial trajectory timing."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reham.contracts import InertialLoadState
from reham.execution.motion import (
    DEFAULT_JOINT_ACC_MAX,
    DEFAULT_JOINT_VEL_MAX,
    JointTimed,
    compute_inertial_Dynamic_scale,
    compute_inertial_dynamic_scale,
    time_parameterize,
)
from reham.execution.trace import TraceGeometry, TraceSession
from traceplan.contract import EndCandidate, SceneSnapshot, Spheres, Timed, TraceResponse
from traceplan.retime import retime


LADDER = dict(tube0=0.004, tube_k=0.022, v_min=0.05, tube_w=0.003, w_min=0.15, guard={"arm": 0.010})
LIMITS = dict(v_max=0.40, a_max=0.50, w_max=1.2, dt=0.05, v_slow=0.05)
LOADED_LIMITS = dict(v_max=0.20, a_max=0.25, w_max=1.2, dt=0.05, v_slow=0.05,
                     qd_max=(2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61))


def test_compute_inertial_dynamic_scale_empty_and_loaded_regimes():
    assert compute_inertial_Dynamic_scale is compute_inertial_dynamic_scale

    # Empty hand always returns (1.0, 1.0), even if a stale load_state exists.
    stale = InertialLoadState(attached=True, estimated_weight_n=10.0, grip_gap_m=0.08, accel_scale=0.35)
    assert compute_inertial_dynamic_scale(None, False, 0.08, False) == (1.0, 1.0)
    assert compute_inertial_dynamic_scale(stale, False, 0.08, False) == (1.0, 1.0)

    # 1 kg heavy block (9.81 N, narrow 40 mm grip, not thin):
    # accel_scale = 1.0 - 0.45 * (9.81 / 10.0) = 0.55855
    load_1kg = InertialLoadState(attached=True, estimated_weight_n=9.81, grip_gap_m=0.040)
    v_1kg, a_1kg = compute_inertial_dynamic_scale(load_1kg, True, 0.040, False)
    assert a_1kg == pytest.approx(1.0 - 0.45 * 0.981, abs=1e-6)
    assert v_1kg == pytest.approx(np.sqrt(a_1kg), abs=1e-6)

    # Wide grasp (> 65 mm, e.g. pumpkin on sensorless drive with weight unknown): -0.20 penalty -> 0.80.
    v_wide, a_wide = compute_inertial_dynamic_scale(None, True, 0.074, False)
    assert a_wide == pytest.approx(0.80)
    assert v_wide == pytest.approx(np.sqrt(0.80))

    # Thin-hold rim / carton flap (held_attached=False, thin_attached=True): -0.20 penalty -> 0.80.
    v_thin, a_thin = compute_inertial_dynamic_scale(None, False, 0.0012, True)
    assert a_thin == pytest.approx(0.80)
    assert v_thin == pytest.approx(np.sqrt(0.80))

    # Combined heavy + wide object clips cleanly at floor accel_scale=0.35, vel_scale >= 0.55.
    heavy_wide = InertialLoadState(attached=True, estimated_weight_n=14.0, grip_gap_m=0.080)
    v_hw, a_hw = compute_inertial_dynamic_scale(heavy_wide, True, 0.080, False)
    assert a_hw == pytest.approx(0.35)
    assert v_hw == pytest.approx(max(0.55, np.sqrt(0.35)))

    # Explicit load_state.accel_scale populated on motion._inertial_load_state is honored directly.
    explicit = InertialLoadState(attached=True, estimated_weight_n=9.8, grip_gap_m=0.072, accel_scale=0.45)
    v_ex, a_ex = compute_inertial_dynamic_scale(explicit, True, 0.072, False)
    assert a_ex == pytest.approx(0.45)
    assert v_ex == pytest.approx(explicit.vel_scale)


def test_time_parameterize_joint_polyline_limits_and_s_ramp_tapering():
    q0 = np.zeros(7)
    q1 = np.array([0.8, -0.5, 0.4, -0.6, 0.5, 0.3, -0.7])
    q_mid = 0.5 * (q0 + q1) + np.array([0.0, 0.08, -0.05, 0.0, 0.0, 0.0, 0.0])
    path = np.stack([q0, q_mid, q1])
    dt = 0.05

    empty = time_parameterize(path, dt=dt, vel_scale=1.0, accel_scale=1.0, smooth_ramp=False)
    assert isinstance(empty, JointTimed)
    assert empty.smooth_ramp is False
    assert empty.t[0] == 0.0 and np.allclose(empty.t, np.arange(len(empty.t)) * dt)
    np.testing.assert_allclose(empty.q[0], q0, atol=1e-12)
    np.testing.assert_allclose(empty.q[-1], q1, atol=1e-12)
    assert empty.speed[0] == 0.0 and empty.speed[-1] == 0.0
    qd_lim = np.asarray(DEFAULT_JOINT_VEL_MAX)
    qdd_lim = np.asarray(DEFAULT_JOINT_ACC_MAX)
    assert np.all(np.abs(empty.qd) <= qd_lim[None, :] + 1e-6)
    assert np.all(np.abs(empty.qdd) <= qdd_lim[None, :] + 1e-6)

    # Compare constant-accel vs smooth S-ramp at identical loaded scales (accel_scale=0.45 < 0.95 auto-enables S-ramp).
    v_sc, a_sc = float(np.sqrt(0.45)), 0.45
    loaded = time_parameterize(path, dt=dt, vel_scale=v_sc, accel_scale=a_sc)
    assert loaded.smooth_ramp is True
    assert loaded.t[-1] > empty.t[-1]
    assert np.all(np.abs(loaded.qd) <= qd_lim[None, :] * v_sc + 1e-6)
    assert np.all(np.abs(loaded.qdd) <= qdd_lim[None, :] * a_sc + 1e-6)

    # First 15% and last 15% of arc length have tapered acceleration well below peak mid-ramp acceleration.
    total_s = loaded.s[-1]
    start_zone = (loaded.s > 0.0) & (loaded.s < 0.10 * total_s)
    end_zone = (loaded.s > 0.90 * total_s) & (loaded.s < total_s)
    peak_accel = float(np.max(np.abs(loaded.accel)))
    assert start_zone.any() and end_zone.any()
    assert float(np.mean(np.abs(loaded.accel[start_zone]))) < 0.70 * peak_accel
    assert float(np.mean(np.abs(loaded.accel[end_zone]))) < 0.70 * peak_accel


def test_time_parameterize_trace_timed_preserves_certificate_and_reduces_liftoff_jerk():
    n = 128
    s = np.linspace(0.0, 1.0, n)
    p = np.c_[0.35 + 0.40 * s, -0.10 + 0.15 * s, np.full(n, 0.25)]
    R = Rotation.from_rotvec(np.outer(s, [0.0, 0.0, 0.6])).as_matrix()
    q = np.outer(s, np.array([0.6, -0.3, 0.2, -0.4, 0.2, 0.3, -0.5]))
    slack = np.where(np.abs(s - 0.55) < 0.06, 0.0065, 0.25)  # includes a tight clearance bottleneck

    cfg = {**{k: LADDER[k] for k in ("tube0", "tube_k", "v_min", "tube_w", "w_min")}, **LOADED_LIMITS}
    base_timed = retime(p, R, q, s, slack, cfg)

    # Default empty-hand scale=1.0 returns the exact Timed object untouched.
    untouched = time_parameterize(base_timed, dt=0.05, vel_scale=1.0, accel_scale=1.0, smooth_ramp=False)
    assert untouched is base_timed

    # Heavy wide payload (accel_scale = 0.40, vel_scale = sqrt(0.40)):
    v_sc, a_sc = float(np.sqrt(0.40)), 0.40
    retimed = time_parameterize(
        base_timed,
        dt=LOADED_LIMITS["dt"],
        vel_scale=v_sc,
        accel_scale=a_sc,
        margins=LADDER,
        limits=LOADED_LIMITS,
    )
    dt = LOADED_LIMITS["dt"]
    assert isinstance(retimed, Timed)
    assert retimed.t[0] == 0.0 and np.allclose(retimed.t, np.arange(len(retimed.t)) * dt, atol=1e-12)
    assert retimed.speed[0] == 0.0 and retimed.speed[-1] == 0.0
    np.testing.assert_allclose(retimed.p[[0, -1]], base_timed.p[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(retimed.R[[0, -1]], base_timed.R[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(retimed.q[[0, -1]], base_timed.q[[0, -1]], atol=1e-12)

    assert retimed.t[-1] > base_timed.t[-1]
    assert retimed.speed.max() <= LOADED_LIMITS["v_max"] * v_sc + 1e-6
    dv_dt = np.abs(np.diff(retimed.speed)) / dt
    assert dv_dt.max() <= LOADED_LIMITS["a_max"] * a_sc + 1e-4

    # Initial lift-off acceleration step (step 0->1) is drastically gentler than unscaled bang-bang lift-off.
    base_liftoff_acc = float((base_timed.speed[1] - base_timed.speed[0]) / dt)
    new_liftoff_acc = float((retimed.speed[1] - retimed.speed[0]) / dt)
    assert new_liftoff_acc < 0.35 * base_liftoff_acc

    # Tube stays strictly within the certified base_timed envelope, and tight-passage speed cap is respected.
    assert retimed.tube.max() <= base_timed.tube.max() + 1e-12
    mid_idx = np.argmin(np.linalg.norm(retimed.p - np.array([0.35 + 0.40 * 0.55, -0.10 + 0.15 * 0.55, 0.25]), axis=1))
    tight_cap = float(np.clip((0.0065 - LADDER["tube0"]) / LADDER["tube_k"], LADDER["v_min"], LOADED_LIMITS["v_max"]))
    assert retimed.speed[mid_idx] <= tight_cap + 1e-6


def test_trace_session_wires_inertial_scaling_for_held_and_thin_payloads():
    dt = 0.05
    n = 64
    s = np.linspace(0.0, 1.0, n)
    p_curve = np.c_[np.linspace(0.30, 0.65, n), np.zeros(n), np.full(n, 0.25)]
    R_curve = np.repeat(np.eye(3)[None], n, 0)
    q_curve = np.outer(s, np.array([0.4, -0.2, 0.1, -0.3, 0.1, 0.2, -0.2]))
    slack = np.full(n, 0.25)

    zeros = np.zeros((16, 16, 16), bool)
    snap = SceneSnapshot(1, np.zeros(3), 0.02, zeros, zeros, zeros, zeros, 0.0, {})
    q_state = np.r_[np.zeros(7), 0.038, -0.038]  # 76 mm wide grasp opening when holding
    rb = NS(
        dt_s=dt,
        steps=0,
        eef_pose=lambda: (np.eye(3), p_curve[0].copy()),
        q=lambda: q_state.copy(),
        joint_vel=lambda: np.zeros(9),
        finger_opening=lambda: float(q_state[7] - q_state[8]),
    )
    checker = NS(
        attached=None,
        pr=np.array([0.004]),
        pg=np.array([0]),
        world_points=lambda qs, f: (np.zeros((len(qs), 1, 3)), None),
    )
    motion = NS(_thin_attached=False, _inertial_load_state=None, box_revision=0)
    h = NS(
        rb=rb,
        held=None,
        motion=motion,
        rm=NS(),
        id_map={"pumpkin": 1},
        objects={1: NS(name="pumpkin")},
        checker=checker,
        cur_stage=None,
        log=lambda *a, **k: None,
        carve_robot=lambda *a, **k: None,
        _tick=lambda *a: None,
    )

    class SessionProbe(TraceSession):
        def robot_geometry(self):
            hand = Spheres(np.zeros((1, 3)), np.array([0.005]), np.array([0]))
            return TraceGeometry(
                LADDER,
                dict(LIMITS),
                dict(LOADED_LIMITS),
                lambda *a: hand,
                lambda *a: hand,
                lambda *a: (lambda R, p, s, qr: None),
                lambda *a: (lambda R, p, qs=None: (True, np.zeros(7))),
                lambda *a: [],
                RuntimeError,
            )

        def _snapshot(self, tag):
            return snap

    def fake_svc_plan(req, snap_arg, arm_cb, ik_cb):
        cfg = {**{k: req.margins[k] for k in ("tube0", "tube_k", "v_min", "tube_w", "w_min")}, **req.limits}
        timed = retime(p_curve, R_curve, q_curve, s, slack, cfg)
        return TraceResponse(
            req.request_id,
            "certified",
            timed=timed,
            end_index=0,
            valid_while={
                "scene_version": snap_arg.version,
                "tube_mm": float(timed.tube.max() * 1e3),
                "holding": req.holding,
                "start_q": req.start_q.copy(),
            },
        )

    tm = SessionProbe(h, device="cpu", budget_ms=5000.0)
    tm._svc = NS(plan=fake_svc_plan)
    ends = [EndCandidate(np.eye(3), p_curve[-1].copy())]

    # 1. Empty hand: scale == (1.0, 1.0), exact default LIMITS preserved.
    req_empty = tm.request(snap, ends, "move_empty", 0.038, None, None, False, "trace")
    assert req_empty.limits["v_max"] == pytest.approx(LIMITS["v_max"])
    assert req_empty.limits["a_max"] == pytest.approx(LIMITS["a_max"])
    assert "inertial_scale" not in req_empty.meta
    resp_empty = tm.plan(req_empty, snap, req_empty.finger)
    assert tm.valid(req_empty, resp_empty, snap)

    # 2. Heavy wide pumpkin held (9.8 N, 76 mm gap -> accel_scale ~ 0.359, vel_scale ~ 0.599):
    h.held = 1
    checker.attached = NS(oid=1, pts_site=np.zeros((2, 3)))
    motion._inertial_load_state = InertialLoadState(attached=True, estimated_weight_n=9.8, grip_gap_m=0.076)
    req_heavy = tm.request(snap, ends, "carry_pumpkin", 0.038, None, None, False, "trace")
    assert req_heavy.limits["a_max"] < LOADED_LIMITS["a_max"] * 0.40
    assert req_heavy.limits["v_max"] < LOADED_LIMITS["v_max"] * 0.65
    assert req_heavy.limits["qd_max"] == LOADED_LIMITS["qd_max"]
    assert "inertial_scale" in req_heavy.meta
    resp_heavy = tm.plan(req_heavy, snap, req_heavy.finger)
    assert resp_heavy.timed.t[-1] > resp_empty.timed.t[-1] * 2.0
    assert tm.valid(req_heavy, resp_heavy, snap)

    # 3. Thin rim-held object (h.held is None, checker.attached is None, motion._thin_attached is True):
    h.held = None
    checker.attached = None
    q_state[7], q_state[8] = 0.0008, -0.0008
    motion._inertial_load_state = None
    motion._thin_attached = True
    req_thin = tm.request(snap, ends, "carry_rim", 0.0008, None, None, False, "trace")
    assert req_thin.meta["phase"] == "carry"
    assert req_thin.limits["a_max"] == pytest.approx(LOADED_LIMITS["a_max"] * 0.80)
    resp_thin = tm.plan(req_thin, snap, req_thin.finger)
    assert resp_thin.timed.t[-1] > resp_empty.timed.t[-1]
    assert tm.valid(req_thin, resp_thin, snap)
