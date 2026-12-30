"""Unit and integration tests for Block 3 task-manifold goal expansion and controlled fallback."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.contracts import OrientationFreedom
from reham.execution.control import execute_group
from reham.execution.manifold import (
    coerce_orientation_freedom,
    expand_jaw_orbit,
    expand_yaw_free,
    rank_manifold_postures,
)
from reham.execution.motion import Attached
from reham.execution.transit import TransitPolicy, compile_ends
from reham.geometry import angle_between, frame_from_axes, rot_z, top_down_rotation
from traceplan import TraceService
from traceplan import synthetic as S
from traceplan.contract import ArmResult, EndCandidate

TRACE_TESTS = Path(__file__).resolve().parents[1] / "trace"
if str(TRACE_TESTS) not in sys.path:
    sys.path.insert(0, str(TRACE_TESTS))


def _assert_so3(R: np.ndarray):
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert float(np.linalg.det(R)) == pytest.approx(1.0, abs=1e-12)


def test_expand_yaw_free_preserves_upright_tilt_and_site_frame():
    R_nom = top_down_rotation(0.35)
    up_site = R_nom[2].copy()  # world +Z expressed in grip-site frame at grasp
    cands = expand_yaw_free(R_nom, up_site=up_site)
    assert len(cands) == 9
    assert [int(round(m["yaw_deg"])) for _, m in cands] == [0, 20, -20, 40, -40, 65, -65, 90, -90]
    for R_c, meta in cands:
        _assert_so3(R_c)
        assert meta["orbit_deg"] == 0.0
        # World +Z tilt of up_site and approach vector is preserved identically under rot_z.
        np.testing.assert_allclose((R_c @ up_site)[2], 1.0, atol=1e-12)
        np.testing.assert_allclose(R_c[2, :], R_nom[2, :], atol=1e-12)

    # Slight 6-degree tilt stays within 10-degree (0.1745 rad) upright tolerance.
    R_slight = frame_from_axes([np.sin(np.deg2rad(6.0)), 0.0, -np.cos(np.deg2rad(6.0))], [0.0, 1.0, 0.0])
    assert len(expand_yaw_free(R_slight, up_site=up_site, upright_tilt_tol_rad=0.1745)) == 9

    # Excessive 22-degree tilt of the grasped up_site is rejected by upright_tilt_tol_rad.
    R_tilted = frame_from_axes([np.sin(np.deg2rad(22.0)), 0.0, -np.cos(np.deg2rad(22.0))], [0.0, 1.0, 0.0])
    assert expand_yaw_free(R_tilted, up_site=up_site, upright_tilt_tol_rad=0.1745) == []


def test_expand_jaw_orbit_preserves_jaw_closing_axis():
    R_nom = frame_from_axes([0.2, -0.1, -0.974679], [0.8, 0.6, 0.0])
    jaw_world = R_nom[:, 0].copy()
    approach_nom = R_nom[:, 2].copy()
    cands = expand_jaw_orbit(R_nom)
    assert len(cands) == 5
    assert [int(round(m["orbit_deg"])) for _, m in cands] == [0, 15, -15, 30, -30]
    for R_c, meta in cands:
        _assert_so3(R_c)
        assert meta["yaw_deg"] == 0.0
        # +X_site (column 0) is the jaw-closing axis and must remain invariant in world frame.
        np.testing.assert_allclose(R_c[:, 0], jaw_world, atol=1e-12)
        deg = abs(meta["orbit_deg"])
        orbit_angle = float(np.rad2deg(np.arccos(np.clip(np.dot(R_c[:, 2], approach_nom), -1.0, 1.0))))
        assert orbit_angle == pytest.approx(deg, abs=1e-9)
        assert float(np.rad2deg(angle_between(R_c, R_nom))) == pytest.approx(deg, abs=1e-9)


def test_rank_manifold_postures_keeps_comfortable_nominal_and_promotes_safer_alternatives():
    limits = np.tile([-2.8, 2.8], (9, 1))
    q_start = np.zeros(7)
    R_nom = top_down_rotation(0.0)
    cands = expand_yaw_free(R_nom, yaw_offsets_deg=(0, 20, -20, 40))

    # Case A: Nominal 0 deg is safe (slack >= 0.10) and comfortable (clearance >= 0.02 m) -> stays #1.
    def ik_nominal_ok(R, p, q, **kw):
        yaw = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
        if abs(yaw) < 1.0:
            return np.full((1, 7), 2.55)  # slack = 0.25 >= JOINT_SLACK (0.10)
        return np.full((1, 7), 0.10)      # even larger slack, nonzero yaw

    rm_a = NS(limits=limits, solve_ik=ik_nominal_ok)
    ck_a = NS(clearance=lambda Q, **kw: {"arm": np.array([0.05]), "palm": np.array([0.04])})
    ranked_a = rank_manifold_postures(rm_a, ck_a, cands, [0.4, 0.0, 0.2], q_start, 0.04, max_ends=4, v3_index=7)
    assert len(ranked_a) == 4
    assert ranked_a[0].end_meta["relaxed_deg"] == 0.0
    assert all(e.v3_index == 7 for e in ranked_a)

    # Case B: Nominal 0 deg is pinned near joint limit (slack 0.02 < 0.10), +20 deg is well inside limits.
    def ik_nominal_pinned(R, p, q, **kw):
        yaw = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
        if abs(yaw) < 1.0:
            return np.array([[2.78, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # slack = 0.02 < 0.10
        if abs(yaw - 20.0) < 1.0:
            return np.array([[0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # slack = 2.50 >= 0.10
        return np.zeros((0, 7))

    rm_b = NS(limits=limits, solve_ik=ik_nominal_pinned)
    ranked_b = rank_manifold_postures(rm_b, ck_a, cands, [0.4, 0.0, 0.2], q_start, 0.04, max_ends=4, v3_index=2)
    assert ranked_b[0].end_meta["yaw_deg"] == pytest.approx(20.0)
    assert ranked_b[0].end_meta["relaxed_deg"] == pytest.approx(20.0)

    # Case C: Nominal 0 deg has cramped obstacle clearance (2 mm < 20 mm), +40 deg has 70 mm clearance.
    def ik_all_safe(R, p, q, **kw):
        yaw = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
        return np.array([[np.deg2rad(yaw), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    def ck_cramped_nominal(Q, **kw):
        q0_deg = abs(float(np.rad2deg(Q[0, 0])))
        clr = 0.07 if q0_deg > 30.0 else 0.002
        return {"arm": np.array([clr]), "finger": np.array([clr])}

    rm_c = NS(limits=limits, solve_ik=ik_all_safe)
    ranked_c = rank_manifold_postures(
        rm_c, NS(clearance=ck_cramped_nominal), cands, [0.4, 0.0, 0.2], q_start, 0.04, max_ends=4
    )
    assert ranked_c[0].end_meta["yaw_deg"] == pytest.approx(40.0)
    assert ranked_c[0].end_meta["relaxed_deg"] == pytest.approx(40.0)


def test_compile_ends_expands_yaw_free_and_orbit_for_dataclass_and_dict():
    assert coerce_orientation_freedom(None).mode == "exact"
    assert coerce_orientation_freedom({"mode": "yaw_free", "yaw_half_range_rad": 0.8}).mode == "yaw_free"
    assert coerce_orientation_freedom(OrientationFreedom(mode="orbit")).mode == "orbit"

    limits = np.tile([-3.0, 3.0], (9, 1))
    rm = NS(limits=limits, solve_ik=lambda R, p, q, **kw: np.zeros((1, 7)))
    h = NS(
        held=1,
        rm=rm,
        tm=NS(remaining_ms=lambda: 2000.0),
        id_map={},
        checker=NS(attached=Attached(1, np.zeros((3, 3)), 0.0, up_site=np.array([0.0, 0.0, -1.0])),
                   clearance=lambda Q, **kw: {"arm": np.array([0.06])}),
    )
    motion = NS(
        h=h,
        gripper_command="close",
        _active_goal_freedoms={0: OrientationFreedom(mode="yaw_free", yaw_half_range_rad=np.deg2rad(45.0))},
        transit_failure=RuntimeError,
    )
    R_down = top_down_rotation(0.0)
    ends, flips = compile_ends(motion, [(0, R_down, np.array([0.4, 0.0, 0.2]))], np.zeros(9), 0.02, "box",
                               allow_standoff=False)
    assert not flips
    # Offsets within +-45 deg are (0, 20, -20, 40, -40) -> 5 distinct postures.
    assert len(ends) == 5
    assert {int(round(e.end_meta["yaw_deg"])) for e in ends} == {0, 20, -20, 40, -40}

    # Plain dict {"mode": "orbit"} with allow_standoff=True produces 5 * 2 = 10 ends (0 and slide standoff).
    motion._active_goal_freedoms = {3: {"mode": "orbit"}}
    motion.gripper_command = "open"
    h.held = None
    h.checker.attached = None
    orbit_ends, _ = compile_ends(motion, [(3, R_down, np.array([0.4, 0.0, 0.15]))], np.zeros(9), 0.04, "handle",
                                 allow_standoff=True)
    assert len(orbit_ends) == 10
    assert {int(round(e.end_meta["orbit_deg"])) for e in orbit_ends} == {0, 15, -15, 30, -30}


def _make_fallback_rig(*, holding: bool):
    motion = TransitPolicy.__new__(TransitPolicy)
    motion.gripper_command = "close" if holding else "open"
    motion._refresh = lambda: None
    motion._attach = lambda name: True
    motion._object_points = lambda name, goals: ()
    motion.transit_failure = RuntimeError
    q_now = np.r_[np.zeros(7), 0.02 if holding else 0.04, -0.02 if holding else -0.04]
    R_down = top_down_rotation(0.0)
    rb = NS(
        steps=0,
        dt_s=0.05,
        grip_cmd=1.0 if holding else -1.0,
        q=lambda: q_now.copy(),
        eef_pose=lambda: (R_down.copy(), np.array([0.4, 0.0, 0.2])),
        finger_opening=lambda: 0.04 if holding else 0.08,
    )
    rm = NS(
        limits=np.tile([-3.0, 3.0], (9, 1)),
        solve_ik=lambda R, p, q, **kw: np.zeros((1, 7)),
        site_pose=lambda qf: (np.repeat(R_down[None], len(qf), 0), np.zeros((len(qf), 3))),
    )
    attached = Attached(1, np.zeros((3, 3)), 0.0, up_site=R_down[2].copy()) if holding else None
    checker = NS(attached=attached, clearance=lambda Q, **kw: {"arm": np.array([0.05])})
    tm = NS(
        budget_ms=1500.0,
        begin_search=lambda: True,
        remaining_ms=lambda: 900.0,
        end_rejections={},
    )
    h = NS(
        rb=rb,
        held=1 if holding else None,
        checker=checker,
        rm=rm,
        tm=tm,
        id_map={},
        objects={},
        last_move={"status": "no_path", "result": "no_path", "why": {"kind": "no_path"}},
        log=lambda *a, **kw: None,
    )
    motion.h = h
    motion.rb = rb
    motion.bridge = NS(
        pose_wxyz=lambda R, p: [*p, 1.0, 0.0, 0.0, 0.0],
        site_rotation=lambda q_wxyz: R_down.copy(),
    )
    return motion, R_down


def test_transit_controlled_fallback_held_and_open_cones_and_execute_group():
    # 1. Held payload fallback: tries narrow yaw cone (+-15, +-30 deg) only and reports manifold_relaxed_deg.
    motion_held, R_down = _make_fallback_rig(holding=True)
    calls_held = []

    def move_held(ends, tag, **kw):
        calls_held.append((list(ends), float(motion_held.h.tm.budget_ms)))
        if len(calls_held) == 1:
            motion_held.h.last_move = {"status": "no_path", "result": "no_path", "why": {"kind": "path_blocked"}}
            return None
        chosen = next((e for e in ends if abs(e.end_meta["yaw_deg"] + 15.0) < 1e-6), None)
        assert chosen is not None
        assert all(e.end_meta["orbit_deg"] == 0.0 for e in ends)
        assert {abs(int(round(e.end_meta["yaw_deg"]))) for e in ends} <= {15, 30}
        motion_held.h.tm.last_end = chosen
        motion_held.h.tm.last_executed = NS(), NS(standoff=0.0), chosen
        motion_held.rb.step_candidate_index = chosen.v3_index
        return NS(status="done")

    motion_held.h.tm.move = move_held
    seg = {
        "object": "mug",
        "checkpoint": "none",
        "_candidate_indices": [4],
        "candidates": [
            {
                "profile": "transit",
                "skill": "move_to_pose",
                "xyz_m": [0.4, 0.0, 0.2],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "orientation_freedom": {"mode": "exact"},
            }
        ],
    }
    res_held = execute_group(motion_held, seg)
    assert res_held["ok"] is True and res_held["reason"] == "arrived"
    assert res_held["candidate"] == 4
    assert res_held["manifold_relaxed_deg"] == pytest.approx(15.0)
    assert len(calls_held) == 2
    assert calls_held[1][1] <= 900.0  # fallback honors remaining_ms() budget
    assert motion_held.h.tm.budget_ms == pytest.approx(1500.0)  # original budget restored

    # 2. Empty open hand fallback: offers yaw (+-20, +-40 deg) + jaw orbit (+-15 deg).
    motion_open, R_down = _make_fallback_rig(holding=False)
    calls_open = []

    def move_open(ends, tag, **kw):
        calls_open.append(list(ends))
        if len(calls_open) == 1:
            motion_open.h.last_move = {"status": "no_path", "result": "no_path", "why": {"kind": "path_blocked"}}
            return None
        # Only orbit -15 deg clears an overhanging shelf lip.
        chosen = next((e for e in ends if abs(e.end_meta["orbit_deg"] + 15.0) < 1e-6), None)
        assert chosen is not None
        motion_open.h.tm.last_end = chosen
        motion_open.h.tm.last_executed = NS(), NS(standoff=0.0), chosen
        motion_open.rb.step_candidate_index = chosen.v3_index
        return NS(status="done")

    motion_open.h.tm.move = move_open
    ok, why, detail = motion_open._transit([(1, R_down, np.array([0.4, 0.0, 0.2]))], "bowl")
    assert ok and why == "arrived"
    assert detail["manifold_relaxed_deg"] == pytest.approx(15.0)
    assert len(calls_open) == 2

    # Disabling fallback suppresses the second attempt.
    calls_open.clear()
    ok2, why2, _ = motion_open._transit(
        [(1, R_down, np.array([0.4, 0.0, 0.2]))], "bowl", allow_manifold_fallback=False
    )
    assert not ok2 and why2 == "no_path" and len(calls_open) == 1


def test_manifold_end_to_end_certifies_with_trace_service_and_calibrated_ik():
    from test_kinematic_backend import make_droid

    rm, _, q_home = make_droid()
    R_start, p_start = rm.site_pose(rm.full_q(q_home))[0][0], rm.site_pose(rm.full_q(q_home))[1][0]
    p_goal = p_start + np.array([0.08, 0.06, -0.04])
    R_nom = top_down_rotation(0.0)

    cands = expand_yaw_free(R_nom)
    ranked = rank_manifold_postures(rm, None, cands, p_goal, q_home[:7], 0.04, max_ends=6, v3_index=0)
    assert len(ranked) >= 3

    # Suppose nominal yaw=0 posture is rejected by arm rollout near a joint/self constraint, while a rotated
    # manifold yaw posture passes certification in TraceService.
    sc = S._scene("manifold_trace", S.box_scene(), p_start, p_goal)
    req = S.make_request(
        sc,
        mode="straight",
        ends=ranked,
        budget_ms=2000.0,
        meta={"pose_search": {"seeds": 2, "posture_retry": 2, "start_slack": 0.8}, "keep_ends": len(ranked)},
    )
    req.start_R, req.start_p, req.start_q = R_start, p_start, q_home[:7].copy()

    def selective_arm(R, p, s, q_ref):
        # Reject postures whose terminal wrist rotation matches nominal yaw=0, accept >= 15 deg yaw relaxation.
        end_yaw_deg = abs(float(np.rad2deg(np.arctan2(R[-1, 1, 0], R[-1, 0, 0]))))
        if end_yaw_deg < 10.0:
            return ArmResult(False, q_ref, "joint_limit", 0.9, detail={"joint": 7, "q": 2.85})
        return ArmResult(True, q_ref, clearance=np.full(len(p), 0.15))

    svc = TraceService({"device": "cpu"})
    resp = svc.plan(req, sc["snap"], selective_arm)
    assert resp.result == "certified"
    winner = req.ends[resp.end_index]
    assert winner.end_meta["relaxed_deg"] >= 20.0
