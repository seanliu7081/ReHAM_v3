"""Unit and invariant tests for Stage 1: 3D axis rotation syntax, read-only pose queries, and zero-step guard."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from reham.agent.actions import ProtocolRepairError, compile_batch, down_reference
from reham.agent.loop import run_episode
from reham.agent.protocol import AgentProtocol, Calibration, _public
from reham.agent.wire import (
    INSTRUCTIONS,
    INSTRUCTIONS_SELF_REPORT,
    INSTRUCTIONS_UNLIMITED,
    harness_schema,
    instructions_for,
    protocol_hash,
)
from reham.execution.pose_query import evaluate_pose_query, hand_axes_and_quat_wxyz, hand_quat_from_axes
from reham.geometry import mat_to_quat_wxyz, quat_wxyz_to_mat, top_down_rotation
from reham.perception.frames import Frame, FrameSet
from reham.robots.droid.protocol import HAND_TO_SITE


def _packet(*ops, meas=(), s="exec", boxes=None):
    return dict(s=s, why="stage1 test", meas=list(meas), ops=list(ops), boxes=boxes)


def test_hand_quat_from_axes_orthonormal_and_droid_site_alignment():
    # Non-unit, non-orthogonal vectors: approach forward-down, jaw slightly tilted from +Y
    q, app_u, jaw_u = hand_axes_and_quat_wxyz([2.0, 0.0, -2.0], [0.5, 3.0, -0.5])
    r_hand = quat_wxyz_to_mat(q)
    assert np.allclose(r_hand.T @ r_hand, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r_hand), 1.0, atol=1e-12)
    # hand +Z must align with unit(approach); hand +Y must align with projected jaw
    assert np.allclose(r_hand[:, 2], np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0), atol=1e-12)
    assert np.allclose(r_hand[:, 1], jaw_u, atol=1e-12)
    assert abs(np.dot(app_u, jaw_u)) < 1e-12

    # Top-down with jaw along world +X must match top_down_rotation(0.0) in DROID site frame
    q_top = hand_quat_from_axes([0.0, 0.0, -1.0], [1.0, 0.0, 0.0])
    r_site = quat_wxyz_to_mat(q_top) @ HAND_TO_SITE
    assert np.allclose(r_site, top_down_rotation(0.0), atol=1e-12)


@pytest.mark.parametrize("bad_app,bad_jaw", [
    ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
    ([1.0, 0.0, 0.0], [-1.0, 0.01, 0.0]),
    ([float("nan"), 0.0, 1.0], [0.0, 1.0, 0.0]),
])
def test_hand_quat_from_axes_rejects_degenerate_or_collinear(bad_app, bad_jaw):
    with pytest.raises(ValueError):
        hand_quat_from_axes(bad_app, bad_jaw)


def test_ax_rotation_token_in_ops_and_freedom_suffixes():
    down0 = (0.0, 1.0, 0.0, 0.0)
    raw = _packet(
        "T 0.4,0.0,0.3 ax=1,0,0:0,1,0 obj=mug",
        "T 0.4,0.0,0.3 ax=.7,0,-.7:0,1,0:orbit obj=bagel",
        "T 0.4,0.0,0.3 ax=0,0,-1:1,0,0:yaw_free obj=cup",
        "C d 0.03,0,0 ax=1,0,0:0,1,0 obj=mug",
    )
    _, batch = compile_batch(raw, frame_id=5, views={}, down0_hand_wxyz=down0)
    modes = [seg.candidates[0].target.orientation_freedom.mode for seg in batch.actions]
    assert modes == ["exact", "orbit", "yaw_free", "exact"]
    q_shelf = batch.actions[0].candidates[0].target.hand_wxyz
    r_hand = quat_wxyz_to_mat(q_shelf)
    assert np.allclose(r_hand[:, 2], [1.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(r_hand[:, 1], [0.0, 1.0, 0.0], atol=1e-9)

    # Reject freedom on contact move, collinear ax=, or malformed ax=
    for invalid_op in (
        "C d 0.02,0,0 ax=1,0,0:0,1,0:orbit obj=mug",
        "T 0.4,0,0.3 ax=1,0,0:1,0,0 obj=mug",
        "T 0.4,0,0.3 ax=1,0,0 obj=mug",
        "T 0.4,0,0.3 ax=1,0,0:0,1,0:bad obj=mug",
    ):
        with pytest.raises(ProtocolRepairError):
            compile_batch(_packet(invalid_op), frame_id=5, views={}, down0_hand_wxyz=down0)


def test_same_turn_point_and_pose_query_chaining_and_read_only_isolation():
    views = {"external_left": (240, 320)}
    raw = _packet(
        "T @p+0,0,0.06 ax=.7,0,-.7:0,1,0:orbit obj=bagel",
        meas=[
            "p: external_left 120,100",
            "g1: pose_from_axes @p+-.03,0,.02 approach=.7,0,-.7 jaw=0,1,0",
            "c1: check_pose @p+0,0,.05 down90 profile=contact",
            "v1: preview @p+0,0,.06 ax=.7,0,-.7:0,1,0:orbit profile=transit obj=bagel",
        ],
        s="exec",
    )
    answer, batch = compile_batch(raw, frame_id=10, views=views)
    assert [m["kind"] for m in answer["measurements"]] == ["point", "pose_from_axes", "check_pose", "preview"]
    assert all(m["read_only"] for m in answer["measurements"][1:])
    assert answer["measurements"][1]["anchor_id"] == "p"
    assert answer["measurements"][3]["orientation_freedom"]["mode"] == "orbit"

    # Read-only pose query ids cannot be referenced as motion anchors
    bad = _packet(
        "T @g1+0,0,0.05 down0",
        meas=["g1: pose_from_axes 0.4,0,0.2 approach=0,0,-1 jaw=1,0,0"],
        s="exec",
    )
    with pytest.raises(ProtocolRepairError):
        compile_batch(bad, frame_id=10, views=views)


class _DummyArmModel:
    def __init__(self):
        self.limits = np.array([[-2.8, 2.8]] * 7 + [[0.0, 0.04], [-0.04, 0.0]], dtype=float)
        self.init_q7 = np.zeros(7, dtype=float)
        self._pad_offset = 0.0

    def full_q(self, q, finger=0.04):
        q = np.atleast_2d(q)
        if q.shape[1] >= 9:
            return q.copy()
        f = np.full((len(q), 1), finger, dtype=float)
        return np.hstack([q[:, :7], f, -f])

    def site_pose(self, qf, R=None, P=None):
        qf = np.atleast_2d(qf)
        n = len(qf)
        r = np.broadcast_to(top_down_rotation(0.0), (n, 3, 3)).copy()
        # Simple linear mapping p = [0.4 + 0.1*q0, 0.1*q1, 0.3 + 0.1*q2]
        p = np.column_stack([0.4 + 0.1 * qf[:, 0], 0.1 * qf[:, 1], 0.3 + 0.1 * qf[:, 2]])
        return r, p

    def ik(self, R_target, p_target, seeds, q_rest=None, iters=90, limit_margin=0.0, finger=0.04):
        seeds = np.atleast_2d(seeds)
        n = len(seeds)
        p_t = np.asarray(p_target, dtype=float).reshape(3)
        q_goal = np.zeros((n, 7), dtype=float)
        q_goal[:, 0] = (p_t[0] - 0.4) / 0.1
        q_goal[:, 1] = p_t[1] / 0.1
        q_goal[:, 2] = (p_t[2] - 0.3) / 0.1
        lo, hi = self.limits[:7, 0] + limit_margin, self.limits[:7, 1] - limit_margin
        q_clipped = np.clip(q_goal, lo, hi)
        r_cur, p_cur = self.site_pose(q_clipped, None, None)
        ep = np.linalg.norm(p_t[None, :] - p_cur, axis=1)
        r_t = np.asarray(R_target, dtype=float).reshape(3, 3)
        er = np.full(n, float(np.linalg.norm(r_t - r_cur[0])))
        ok = (ep < 2e-3) & (er < 5e-2)
        return q_clipped, ok, ep, er


def test_agent_protocol_measure_zero_steps_public_filter_and_unavailable_anchor():
    rm = _DummyArmModel()
    q0 = np.zeros(9, dtype=float)
    q0[7], q0[8] = 0.04, -0.04
    rb = NS(
        model=rm,
        steps=12,
        max_steps=450,
        grip_cmd=-1,
        dt_s=1.0 / 15.0,
        q=lambda: q0.copy(),
        joint_vel=lambda: np.zeros(9, dtype=float),
        finger_opening=lambda: 0.08,
    )
    events = []
    h = NS(
        rb=rb,
        rm=rm,
        seg=None,
        instruction="test task",
        astra=NS(calls=[], max_calls=None, effort="high"),
        log=lambda ev, **kw: events.append((ev, kw)),
    )
    cal = Calibration(
        HAND_TO_SITE.copy(),
        {"nominal_open_inner_gap_m": 0.0847, "nominal_empty_closed_inner_gap_m": 0.00155},
        {"external_left": "external_left"},
        1.0 / 15.0,
    )
    proto = AgentProtocol(h, cal)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    depth = np.full((32, 32), np.nan, dtype=np.float32)  # point p will be unavailable
    K = np.array([[30.0, 0.0, 16.0], [0.0, 30.0, 16.0], [0.0, 0.0, 1.0]])
    assert harness_schema()["properties"]["s"]["enum"] == ["exec", "meas"]
    frame = Frame("external_left", rgb, depth, K, np.eye(4), np.zeros((32, 32), dtype=bool), 12, q0.copy(), dt_s=1.0 / 15.0)
    frames = FrameSet(["external_left"], [frame], dt_s=1.0 / 15.0)

    raw = _packet(
        meas=[
            "p_bad: external_left 10,10",
            "g_dep: pose_from_axes @p_bad+0,0,.02 approach=0,0,-1 jaw=1,0,0",
            "g_ok: pose_from_axes 0.45,-0.05,0.32 approach=0,0,-1 jaw=1,0,0",
            "c_ok: check_pose 0.45,-0.05,0.32 down0 profile=contact",
            "v_unreach: preview 9.0,0.0,0.3 down0 profile=transit",
        ],
        s="meas",
    )
    down0 = down_reference(proto.measured_pose()[3:7], HAND_TO_SITE)
    answer, batch = compile_batch(raw, frame_id=12, views={"external_left": (32, 32)}, down0_hand_wxyz=down0)
    proto._remember(12, answer)  # must not raise KeyError on None view/pixel/query
    np_state_before = np.random.get_state()[1].copy()
    out = proto.measure(frames, batch.measurements, captured_at_s=1.0)
    np_state_after = np.random.get_state()[1].copy()

    assert rb.steps == 12, "Read-only queries must consume 0 physical steps"
    assert np.array_equal(np_state_before, np_state_after), "Global NumPy RNG must remain untouched"
    assert [r["id"] for r in out["results"]] == ["p_bad", "g_dep", "g_ok", "c_ok", "v_unreach"]
    assert out["results"][1]["status"] == "unavailable"
    assert out["results"][2]["status"] == "ok" and out["results"][2]["reachable"] is True
    assert out["results"][3]["status"] == "ok" and out["results"][3]["reachable"] is True
    assert out["results"][4]["status"] == "ok" and out["results"][4]["plan_ok"] is False
    assert "g_ok" not in proto.active_anchors
    # Verify _public allows full tool_results record without private-field exceptions
    cleaned = _public({"tool_results": [out]})
    assert len(cleaned["tool_results"][0]["results"]) == 5


def test_zero_step_exec_stagnation_triggers_settle_hold(monkeypatch):
    steps_box = [0]
    hold_calls = []

    rb = NS(
        steps=0,
        step_queue=0,
        step_segment_id=None,
        step_candidate_index=None,
        step_phase="",
    )

    def advance_hold(ticks):
        hold_calls.append(ticks)
        rb.steps += ticks

    motion = NS(gripper_command="open", settle_hold=advance_hold)
    h = NS(
        rb=rb,
        astra=NS(calls=[]),
        timing={},
        elapsed=lambda: 1.0,
        log=lambda *a, **kw: None,
        program=None,
    )
    budget_stops = [None, None, None, "step_budget"]

    class _FakeEngine:
        def __init__(self, session, finish):
            self.finish = finish
            self.local = NS(take_exposure=lambda: None)
            self.grasp = NS(last_open=None)
            self.pending = []
            self.obstacles = NS(snapshot=lambda: {})

        def execute(self, batch, queue, measurements, history):
            # Simulates 0-step no_path failure on s="exec"
            return None, {"kind": "execution_feedback", "reason": "no_path"}

    monkeypatch.setattr("reham.agent.loop.ExecutionEngine", _FakeEngine)

    def fake_decide(frames, context, captured):
        h.astra.calls.append(1)
        ans = {"status": "execute", "why": "try", "segments": [], "measurements": []}
        b = NS(status="execute", measurements=())
        return ans, b, None

    session = NS(
        h=h,
        motion=motion,
        policy=NS(history_size=6, tool_history_size=2),
        budget=NS(
            stop=lambda request=True: budget_stops.pop(0),
            steps_left=100,
        ),
        capture=lambda: "frames",
        observe=lambda f: None,
        decide=fake_decide,
    )
    status = run_episode(session, "init_frames")
    assert status == "step_budget"
    assert hold_calls == [15], "3 consecutive 0-step exec turns must advance 15 settle_hold ticks"


def test_micro_step_and_refused_settle_hold_stagnation_guards(monkeypatch):
    # 1) Micro-step stagnation (<=4 steps and <4 mm EEF motion) triggers 15-tick settle_hold
    hold_calls = []
    pos = np.array([0.45, 0.0, 0.12], dtype=float)
    rb_m = NS(steps=0, step_queue=0, step_segment_id=None, step_candidate_index=None, step_phase="",
              eef_pose=lambda: (np.eye(3), pos.copy()))

    def advance_hold(ticks):
        hold_calls.append(ticks)
        rb_m.steps += ticks

    motion_m = NS(gripper_command="close", settle_hold=advance_hold)
    h_m = NS(rb=rb_m, astra=NS(calls=[]), timing={}, elapsed=lambda: 1.0, log=lambda *a, **kw: None, program=None)
    stops_m = [None, None, None, "step_budget"]

    class _MicroEngine:
        def __init__(self, session, finish):
            self.finish = finish
            self.local = NS(take_exposure=lambda: None)
            self.grasp = NS(last_open=None)
            self.pending = []
            self.obstacles = NS(snapshot=lambda: {})

        def execute(self, batch, queue, measurements, history):
            rb_m.steps += 2
            pos[0] += 0.0015
            return None, {"kind": "execution_feedback", "reason": "segment_stall"}

    monkeypatch.setattr("reham.agent.loop.ExecutionEngine", _MicroEngine)
    sess_m = NS(
        h=h_m,
        motion=motion_m,
        policy=NS(history_size=6, tool_history_size=2),
        budget=NS(stop=lambda request=True: stops_m.pop(0), steps_left=100),
        capture=lambda: "frames",
        observe=lambda f: None,
        decide=lambda f, c, cap: (
            h_m.astra.calls.append(1) or {"status": "execute", "why": "nudge", "segments": [], "measurements": []},
            NS(status="execute", measurements=()),
            None,
        ),
    )
    assert run_episode(sess_m, "init_frames") == "step_budget"
    assert hold_calls == [15]

    # 2) Refused settle_hold at a joint limit warns and terminates cleanly at 8 turns instead of 300+
    seen_warnings = []
    rb_r = NS(steps=2172, step_queue=0, step_segment_id=None, step_candidate_index=None, step_phase="",
              eef_pose=lambda: (np.eye(3), np.array([0.45, 0.0, 0.30])))
    motion_r = NS(gripper_command="open", settle_hold=lambda ticks: (0, "joint_limit"))
    h_r = NS(rb=rb_r, astra=NS(calls=[]), timing={}, elapsed=lambda: 1.0, log=lambda *a, **kw: None, program=None)

    def decide_r(frames, context, captured):
        if "stagnation_warning" in context["feedback"]:
            seen_warnings.append(context["feedback"]["stagnation_warning"])
        h_r.astra.calls.append(1)
        return (
            {"status": "measure", "why": "preview", "segments": [], "measurements": [{"id": "v1"}]},
            NS(status="measure", measurements=({"id": "v1"},)),
            {"status": "ok", "elapsed_s": 0.01, "results": [{"id": "v1", "status": "ok"}], "captured_at_s": 0.0},
        )

    sess_r = NS(
        h=h_r,
        motion=motion_r,
        policy=NS(history_size=6, tool_history_size=2),
        budget=NS(stop=lambda request=True: None, steps_left=528),
        capture=lambda: NS(step=2172),
        observe=lambda f: None,
        decide=decide_r,
    )
    assert run_episode(sess_r, NS(step=2172)) == "step_budget"
    assert len(h_r.astra.calls) == 8
    assert len(seen_warnings) >= 4


def _run_droid_harness_preview_check(tmp_path, trace_device: str, gripper_closed_unattached: bool):
    pytest.importorskip("traceplan")
    from reham.robots.droid.droid_model import DroidRobotModel
    from reham.robots.droid.protocol import calibration
    from reham.robots.droid.reham import ReHAMHarness, ReHAMMotion

    rm = DroidRobotModel()
    q0 = np.r_[rm.init_q7.copy(), 0.015 if gripper_closed_unattached else 0.04, -0.015 if gripper_closed_unattached else -0.04]

    class _FakeDroidRobot:
        def __init__(self):
            self.model = rm
            self._q = q0.copy()
            self.steps = 7
            self.max_steps = 450
            self.grip_cmd = 1.0 if gripper_closed_unattached else -1.0
            self.dt_s = 1.0 / 15.0
            self.posture = rm.init_q7.copy()

        def q(self):
            return self._q.copy()

        def joint_vel(self):
            return np.zeros(9, dtype=float)

        def eef_pose(self):
            r, p = rm.site_pose(self._q[None])
            return r[0], p[0]

        def finger_opening(self):
            return float(self._q[7] - self._q[8] + 2.0 * rm._pad_offset)

        def measured_opening(self, q=None):
            arr = self._q if q is None else np.asarray(q, dtype=float)
            return float(arr[7] - arr[8] + 2.0 * rm._pad_offset)

        def step(self, *a, **kw):
            raise AssertionError("Read-only preview must NEVER step the physical robot!")

    rb = _FakeDroidRobot()
    astra = NS(calls=[], max_calls=None, effort="high")
    h = ReHAMHarness(rb, "pick bagel", tmp_path, astra, segmenter=None, log_images=False,
                     trace_device=trace_device, trace_budget_ms=1500.0)
    try:
        k_mat = np.array([[200.0, 0.0, 32.0], [0.0, 200.0, 24.0], [0.0, 0.0, 1.0]])
        t_wc = np.array([
            [0.0, 1.0, 0.0, 0.45],
            [1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.70],
            [0.0, 0.0, 0.0, 1.0],
        ])
        depth = np.full((48, 64), 0.70, dtype=np.float32)
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        rmask = np.zeros((48, 64), dtype=bool)
        f_l = Frame("external_left", rgb, depth, k_mat, t_wc, rmask, 7, q0.copy(), dt_s=1.0 / 15.0)
        f_r = Frame("external_right", rgb, depth, k_mat, t_wc, rmask, 7, q0.copy(), dt_s=1.0 / 15.0)
        f_w = Frame("wrist", rgb, depth, k_mat, t_wc, rmask, 7, q0.copy(), dt_s=1.0 / 15.0)
        h.build_scene((f_l, f_r))
        cal = calibration(h)
        proto = AgentProtocol(h, cal)
        motion = ReHAMMotion(h, proto)
        motion.observe(f_l, f_r, f_w)
        if gripper_closed_unattached:
            motion.gripper_command = "close"
            h.held = None
            # Trigger GPU DeviceESDF stream population before read-only snapshot!
            h.checker.clearance(q0[:7][None, :], finger=0.015, unknown=False)

        _, p_cur = rb.eef_pose()
        target_transit = f"{p_cur[0] + 0.05:.4f},{p_cur[1] - 0.04:.4f},{p_cur[2] - 0.03:.4f}"
        target_contact = f"{p_cur[0]:.4f},{p_cur[1]:.4f},{p_cur[2] - 0.02:.4f}"
        frames = FrameSet(["external_left", "external_right", "wrist"], [f_l, f_r, f_w], dt_s=1.0 / 15.0)
        down0 = down_reference(proto.measured_pose()[3:7], cal.hand_to_site)
        raw = _packet(
            meas=[
                f"pfa: pose_from_axes {target_transit} approach=.4,0,-.9 jaw=0,1,0",
                f"chk: check_pose {target_transit} ax=.4,0,-.9:0,1,0 profile=contact",
                f"prv_t: preview {target_transit} ax=.4,0,-.9:0,1,0:orbit profile=transit",
                f"prv_c: preview {target_contact} keep profile=contact",
            ],
            s="meas",
        )
        _, batch = compile_batch(raw, frame_id=7, views={k: (48, 64) for k in frames}, down0_hand_wxyz=down0)

        rng_before = h.planner.rng.bit_generator.state
        tm_n_before = h.tm.n
        label_before = h.scene.label.copy()
        out = proto.measure(frames, batch.measurements, captured_at_s=2.0)

        assert rb.steps == 7
        assert h.tm.n == tm_n_before
        assert h.planner.rng.bit_generator.state == rng_before
        assert np.array_equal(h.scene.label, label_before)
        res_by_id = {r["id"]: r for r in out["results"]}
        for qid in ("pfa", "chk", "prv_t", "prv_c"):
            assert res_by_id[qid]["status"] == "ok", f"{qid} failed: {res_by_id[qid]}"
        assert res_by_id["pfa"]["reachable"] is True
        assert res_by_id["chk"]["reachable"] is True
        assert res_by_id["prv_t"]["mode"] == "trace"
        assert res_by_id["prv_c"]["mode"] == "contact_estimate"
        assert res_by_id["prv_c"]["plan_ok"] is True
    finally:
        h.close()


def test_full_droid_harness_readonly_preview_transit_and_contact(tmp_path):
    _run_droid_harness_preview_check(tmp_path / "cpu_open", "cpu", False)
    _run_droid_harness_preview_check(tmp_path / "cpu_closed", "cpu", True)
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        _run_droid_harness_preview_check(tmp_path / "cuda_closed", "cuda:0", True)


def test_dual_robolab_eval_modes_prompts_schemas_and_loop(monkeypatch):
    from pathlib import Path
    from reham.agent.policy import Policy

    assert INSTRUCTIONS == INSTRUCTIONS_UNLIMITED
    assert instructions_for("unlimited") == INSTRUCTIONS_UNLIMITED
    assert instructions_for("self_report") == INSTRUCTIONS_SELF_REPORT
    assert harness_schema("unlimited")["properties"]["s"]["enum"] == ["exec", "meas"]
    assert harness_schema("self_report")["properties"]["s"]["enum"] == ["exec", "meas", "done", "block"]
    assert protocol_hash("unlimited") != protocol_hash("self_report")

    p_unlim = Policy(eval_mode="unlimited")
    p_self = Policy(eval_mode="self_report")
    assert p_unlim.manifest()["protocol_sha256"] == protocol_hash("unlimited")
    assert p_self.manifest()["protocol_sha256"] == protocol_hash("self_report")

    # Verify docs/ROBOLAB_EVAL_PROMPTS.md embeds both exact verbatim prompts
    doc_txt = (Path(__file__).resolve().parents[2] / "docs" / "ROBOLAB_EVAL_PROMPTS.md").read_text()
    assert INSTRUCTIONS_UNLIMITED in doc_txt
    assert INSTRUCTIONS_SELF_REPORT in doc_txt

    # Verify run_episode returns "blocked" immediately under eval_mode="self_report",
    # whereas eval_mode="unlimited" keeps working until step_budget.
    class _StubEngine:
        def __init__(self, session, finish):
            self.finish = finish
            self.local = NS(take_exposure=lambda: None)
            self.grasp = NS(last_open=None)
            self.pending = []
            self.obstacles = NS(snapshot=lambda: {})

    monkeypatch.setattr("reham.agent.loop.ExecutionEngine", _StubEngine)
    rb = NS(steps=0, step_queue=0, step_segment_id=None, step_candidate_index=None, step_phase="")
    h = NS(rb=rb, astra=NS(calls=[]), timing={}, elapsed=lambda: 1.0, log=lambda *a, **kw: None, program=None, finished=True)
    sess_self = NS(
        h=h,
        motion=NS(gripper_command="open", settle_hold=lambda t: None),
        policy=NS(history_size=6, tool_history_size=2, eval_mode="self_report"),
        budget=NS(stop=lambda request=True: None, steps_left=100),
        capture=lambda: "frames",
        observe=lambda f: None,
        decide=lambda f, c, cap: (
            h.astra.calls.append(1) or {"status": "blocked", "why": "stuck", "segments": [], "measurements": []},
            NS(status="blocked", measurements=()),
            None,
        ),
    )
    assert run_episode(sess_self, "init_frames") == "blocked"
    assert h.finished is False
