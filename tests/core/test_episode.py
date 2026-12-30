"""Shared episode and execution behavior, independent of either simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.llm import AstraError
from reham.agent.loop import run_episode
from reham.agent.budget import EpisodeBudget
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.ownership import StaticScene
from reham.execution.batch import ActionBatch, TransitObstacleMap
from reham.execution.engine import GraspHistory
from reham.execution.steps import issue_step
from reham.perception.frames import Frame, FrameSet
from reham.agent.actions import compile_dsl, ProtocolRepairError


def batch(*ops, meas=(), status="exec"):
    return compile_dsl(dict(s=status, ops=list(ops), meas=list(meas), boxes=None, why="test"),
                       frame_id=0, views={"external": (512, 512), "wrist": (512, 512)})


@pytest.fixture(autouse=True)
def fake_control(monkeypatch):
    monkeypatch.setattr("reham.execution.engine.execute_segment",
                        lambda motion, segment, **kwargs: motion.run_segment(segment))


class Port:
    """Script observations and single segment outcomes around the real episode loop."""
    views = ("external", "wrist")

    def __init__(self, replies, results=()):
        self.replies, self.results = iter(replies), iter(results)
        self.contexts, self.sent, self.events = [], [], []
        rb = NS(steps=0, finger_opening=lambda: .022, eef_pose=lambda: (np.eye(3), np.array([0., 0., .1])))
        h = NS(rb=rb, held=None, ex=NS(_stop=self.stop), cm=None, max_wall_s=None, elapsed=lambda: .2, ledger=[], timing={},
               astra=NS(calls=[]), finished=False, log=lambda event, **kw: self.events.append(event))
        from dataclasses import replace
        self.h, self.policy = h, replace(DEFAULT_POLICY, eval_mode="self_report")
        self.protocol = NS(active_anchors={}, measured_pose=lambda: [0, 0, .1, 1, 0, 0, 0])
        self.motion = NS(gripper_command="keep", set_obstacles=lambda value: None,
                         run_segment=self.run_segment, clear_view_retract=lambda *a: None,
                         settle_hold=lambda n: (n, None), _at_stop=lambda gap: gap <= .0005, holds_object=lambda: False)
        self.budget = EpisodeBudget(h, .05)
        self.world = StaticScene(h, NS(views=dict(zip(self.views, self.views)), dt_s=.05), self.protocol.active_anchors)
        self.observed = []
        self.stops = 0

    def capture(self):
        K = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
        return FrameSet(self.views, [
            Frame(name, np.zeros((8, 8, 3), np.uint8), np.full((8, 8), .1), K, np.eye(4),
                  np.zeros((8, 8), bool), self.h.rb.steps, np.zeros(9), dt_s=.05) for name in self.views])

    def observe(self, frames):
        assert frames.step == self.h.rb.steps
        self.observed.append(frames.step)

    def decide(self, frames, context, captured):
        self.contexts.append(context)
        self.h.astra.calls.append({})
        ans = next(self.replies)
        if isinstance(ans, Exception):
            raise ans
        ans = dict(ans, frame_id=frames.step)
        parsed = ActionBatch.parse(ans, frames.step)
        measured = self.measure(frames, parsed.measurements, captured) if parsed.measurements else None
        return ans, parsed, measured

    def measure(self, frames, requests, captured):
        assert frames.step == requests[0]["frame_id"]
        return dict(results=[dict(id=requests[0]["id"], status="ok")], status="ok",
                    captured_at_s=captured, elapsed_s=.03)

    def stop(self, cm):
        self.stops += 1
        issue_step(self.h.rb, [0.], lambda: None, phase="brake")
        self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return dict(brake_state="stopped")

    def run_segment(self, segment):
        self.sent.append(segment)
        result = dict(ok=True, reason="reached", actions=1, candidate=0)
        result.update(next(self.results))
        for _ in range(result["actions"]):
            issue_step(self.h.rb, [0.], lambda: None)
            self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return result


def test_inline_measure_and_checkpoint_preserve_pending_intents():
    a = batch("close obj=part @held", "T @p+0,0,.04 down30", meas=["p: wrist 10,20"])
    p = Port([a, batch(status="done"), batch(status="done")], [{}])
    assert run_episode(p, p.capture()) == "finished"
    assert p.h.finished and len(p.sent) == 1
    assert p.contexts[1]["tool_results"][0]["results"] == [dict(id="p", status="ok")]
    assert p.events.index("v3_measure") < p.events.index("v3_segment_start")
    c = p.contexts[1]
    assert c["feedback"]["reason"] == "visual_checkpoint"
    assert c["feedback"]["evidence"]["object"] == "part"
    pending, = c["queue_remaining"]
    action, = pending["candidates"]
    assert action["anchor_id"] == "p" and action["offset_xyz_m"] == [0, 0, .04]
    assert "_eligible_indices" not in pending
    assert p.h.timing["measure"] == .03


def test_original_index_survives_successor_filter():
    a = batch("T 0,0,.3", "C 0,0,.2 | C 0,0,.25")
    p = Port([a, batch(status="done"), batch(status="done")], [
        dict(next_entry=dict(status="executable", eligible_candidate_indices=[1])), dict(candidate=1)])
    assert run_episode(p, p.capture()) == "finished"
    assert p.sent[1]["_eligible_indices"] == [1]
    assert len(p.sent[1]["candidates"]) == 2
    assert "_eligible_indices" not in a["segments"][1]


@pytest.mark.parametrize("reason,actions", [("no_path", 0), ("obstacle_clearance", 2),
                                             ("grip_lost", 2)])
def test_local_refusal_stops_and_hands_fresh_feedback_to_next_turn(reason, actions):
    p = Port([batch("T 0,0,.3", "C d 0,0,-.02"), batch("wait 1"), batch(status="block")],
             [dict(ok=False, reason=reason, actions=actions), {}])
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == 2 and len(p.contexts) == 3 and p.stops == 1
    assert p.observed == [0, actions + 1, actions + 2]
    assert p.h.ledger[0]["status"] == "interrupted" and p.h.ledger[1]["status"] == "succeeded"
    feedback = p.contexts[1]["feedback"]
    assert feedback["reason"] == reason and feedback["evidence"]["measured_gap_mm"] == 22.
    assert feedback["evidence"]["measured_pose_wxyz"] == p.protocol.measured_pose()
    assert p.contexts[1]["queue_remaining"][0]["id"] == "segment_02"


def test_closed_stop_interrupts_before_lift_and_returns_measured_state():
    p = Port([batch("close obj=part", "C d 0,0,.04"), batch("open"), batch(status="block")], [{}, {}])
    p.h.rb.finger_opening = lambda: .0001
    assert run_episode(p, p.capture()) == "blocked"
    assert p.observed == [0, 2, 3] and p.stops == 1
    assert [entry["status"] for entry in p.h.ledger] == ["interrupted", "succeeded"]
    assert [s["candidates"][0]["gripper"] for s in p.sent] == ["close", "open"]
    assert p.contexts[1]["feedback"]["reason"] == "empty_grasp"
    assert p.contexts[1]["feedback"]["evidence"]["measured_gap_mm"] == .1


def test_measurement_turn_has_no_actuation_and_repair_bounded():
    measure = batch(status="meas", meas=["p: external 4,7"])
    p = Port([measure, ProtocolRepairError("bad"), ProtocolRepairError("bad")])
    assert run_episode(p, p.capture()) == "blocked"
    assert not p.h.ledger and not p.sent
    assert p.contexts[1]["feedback"]["request_ids"] == ["p"]
    assert p.contexts[2]["feedback"]["kind"] == "protocol_error"
    assert len(p.contexts) == 3


@pytest.mark.parametrize("code, status", [("budget", "call_budget"), ("transport", "model_error")])
def test_model_error_finishes_without_simulator_steps(code, status):
    p = Port([AstraError("failed", code=code)])
    assert run_episode(p, p.capture()) == status
    assert p.h.rb.steps == 0 and p.h.model_error.code == code


def test_unacknowledged_command_stops_before_successor_or_model_request():
    p = Port([batch("close", "open")])
    def outstanding(segment):
        p.sent.append(segment)
        p.h.rb.step_ledger = NS(pending=object())
        return dict(ok=False, reason="interrupted", actions=0)
    p.motion.run_segment = outstanding
    assert run_episode(p, p.capture()) == "unreconciled_command"
    assert len(p.sent) == len(p.contexts) == 1 and p.stops == 0


@pytest.mark.parametrize("actions,ok", [(0, False), (3, False), (3, True)])
def test_semantic_release_requires_confirmed_motion(actions, ok):
    g = GraspHistory(last_grasp="box")
    g.update({}, dict(skill="set_gripper", gripper="open"),
             dict(ok=ok, reason="arrived" if ok else "stalled", actions=actions))
    assert g.release_settled is ok
    assert (g.last_release if ok else g.last_grasp) == "box"
    assert (g.last_grasp if ok else g.last_release) is None


def test_same_frame_and_obstacle_version_are_required():
    with pytest.raises(ValueError):
        FrameSet(["a", "b"], [NS(step=1), NS(step=2)])
    with pytest.raises(ValueError):
        ActionBatch.parse(dict(status="execute", segments=[], measurements=[], obstacle_map=None), 0)
    m = TransitObstacleMap()
    m.update(dict(avoid_boxes=[{"x": 1}], clearance_m=.02), 17)
    m.snapshot()["avoid_boxes"].clear()
    m.update(None, 18)
    assert m.snapshot()["avoid_boxes"] and m.updated_at_step == 17 and m.revision == 1


@pytest.mark.parametrize("host_step", [0, 1])
def test_interrupted_step_is_reconciled_after_host_reset(host_step):
    rb = NS(steps=0, step_queue=5, step_candidate_index=2)
    def terminate():
        raise EOFError
    with pytest.raises(EOFError):
        issue_step(rb, [1.], terminate)
    with pytest.raises(RuntimeError):
        issue_step(rb, [1.], lambda: 1)
    assert rb.steps == 0 and rb.step_ledger.pending.candidate == 2
    rb.step_ledger.reconcile_terminal(host_step)
    assert rb.step_ledger.summary() == dict(issued=1, executed=host_step, acknowledged=0, unresolved=0)


def test_invalid_command_rejected_before_publish():
    rb = NS(steps=0)
    with pytest.raises(ValueError):
        issue_step(rb, [float("nan")], lambda: pytest.fail("must not reach actuator"))
    assert issue_step(rb, [0.], lambda: "frame") == "frame"
    assert rb.steps == 1


def local_port(ops, mode="active", results=None):
    """One authorized queue, followed by a deliberate terminal handoff."""
    from dataclasses import replace

    p = Port([batch(*ops), batch(status="block")],
             [{} for _ in ops] if results is None else results)
    p.policy = replace(DEFAULT_POLICY, local_control=mode, eval_mode="self_report")
    rb = p.h.rb
    rb.q = lambda: np.zeros(9)
    rb.joint_vel = lambda: np.zeros(7)
    p.motion.candidate_pose = lambda c, R, xyz: (R, xyz)
    p.motion.gripper_command = "open"
    p.protocol.pose_wxyz = lambda R, xyz: [*xyz, 1., 0., 0., 0.]
    p.details = []
    p.h.log = lambda event, **kw: p.details.append((event, kw))
    return p


@pytest.mark.parametrize("mode,allow,n,decision", [
    ("active", True, 3, "continue"), ("active", False, 2, "review"),
    ("shadow", True, 2, "continue"), ("off", True, 2, None)])
def test_local_hold_needs_evidence_and_active_mode(monkeypatch, mode, allow, n, decision):
    p = local_port(["close obj=part", "C d 0,0,.04 obj=part @held", "T 0,0,.3 obj=part"], mode)
    monkeypatch.setattr("reham.execution.transfer.assess_lift",
                        lambda *a: dict(allow=allow, reason="test_evidence"))
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == n and p.h.rb.steps == n
    assert len(p.contexts[1]["queue_remaining"]) == 3 - n
    events = [e for tag, e in p.details if tag == "v2_decision"]
    assert [e["decision"] for e in events] == ([decision] if decision else [])
    assert p.observed == ([0, 2, 3] if n == 3 else [0, 2])
    if mode == "active" and allow:
        assert p.sent[-1]["_eligible_indices"] == [0]
        assert p.contexts[1]["feedback"]["reason"] == "batch_complete"


@pytest.mark.parametrize("successor,reason", [
    ("T 0,0,.3 obj=other", "different_carry_object"),
    ("open obj=part", "expected_guarded_transit"),
    ("C 0,0,.1 obj=part", "expected_guarded_transit"),
    ("T 0,0,.3 obj=part", "infeasible_successor")])
def test_local_proof_cannot_approve_unrelated_or_unreachable_actions(monkeypatch, successor, reason):
    p = local_port(["close obj=part", "C d 0,0,.04 obj=part @held", successor])
    p.motion.candidate_pose = lambda *args: None
    monkeypatch.setattr("reham.execution.transfer.assess_lift", lambda *a: dict(allow=True, reason="test"))
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == 2
    assert p.contexts[1]["feedback"]["evidence"]["local_evidence"]["reason"] == reason


@pytest.mark.parametrize("missing", ["close", "lift", "explicit", "frame", "stale_anchor"])
def test_local_unknown_and_visual_checkpoint_release_no_actions(monkeypatch, missing):
    checkpoint = "@obs" if missing == "explicit" else "@held"
    ops = ["close obj=part", f"C d 0,0,.04 obj=part {checkpoint}", "T 0,0,.3 obj=part"]
    if missing == "stale_anchor":
        ops.append("C @part+0,0,.01 obj=part")
        initial = compile_dsl(dict(s="exec", ops=ops, meas=[], boxes=None, why="test"),
                              frame_id=0, views={"wrist": (512, 512)}, active_anchors={"part": dict(frame_id=0)})
        p = local_port(ops[:-1])
        p.replies = iter([initial, batch(status="block")])
        p.protocol.active_anchors["part"] = dict(xyz_m=[0., 0., .1], query="part")
        p.motion.gripper_command = "close"
        p.motion.holds_object = lambda: True
    else:
        p = local_port(ops)
    if missing == "frame":
        p.h.rb.q = lambda: np.ones(9)
    def execute(segment):
        result = p.run_segment(segment)
        if len(p.sent) == {"close": 1, "lift": 2}.get(missing):
            p.h.rb.step_ledger.receipts[-1].post_status = "pending"
        return result
    p.motion.run_segment = execute
    monkeypatch.setattr("reham.execution.transfer.assess_lift", lambda *a: dict(allow=True, reason="test"))
    if missing in ("close", "lift"):
        assert run_episode(p, p.capture()) == "unreconciled_command"
        assert len(p.sent) == (1 if missing == "close" else 2)
        return
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == 2 and p.contexts[1]["feedback"]["reason"] == "visual_checkpoint"
    if missing == "stale_anchor":
        assert p.contexts[1]["feedback"]["evidence"]["local_evidence"]["reason"] == "moved_anchor"
        assert "part" not in p.protocol.active_anchors


def test_local_release_can_continue_into_new_transit_but_never_claim_success(monkeypatch):
    p = local_port(["close obj=part", "T 0,0,.2 obj=part", "open obj=part",
                    "C d 0,0,.05 obj=part @rel", "T .2,0,.3 obj=next @obs", "wait 1"])
    def execute(segment):
        result = p.run_segment(segment)
        if len(p.sent) == 2:
            p.h.held = 1
        elif len(p.sent) == 3:
            p.h.held = None
        return result
    p.motion.run_segment = execute
    p.motion._payload_world = lambda: np.ones((12, 3))
    def release(session, name, mark):
        assert name == "part" and mark["step"] == 3 and mark["before_gap_m"] == .022
        assert mark["held_xyz_m"].shape == (12, 3)
        return dict(allow=True, reason="test")
    monkeypatch.setattr("reham.execution.transfer.assess_release", release)
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == 5 and not p.h.finished
    assert p.contexts[1]["feedback"]["evidence"]["state"] == "observe"


@pytest.mark.parametrize("case", ["pass", "twice", "collision", "progress", "rest", "unknown", "contact",
                                  "missed", "ack", "shadow", "off", "load", "multiple", "velocity"])
def test_local_tracking_stop_has_one_fresh_attempt_at_original_world_goal(case):
    detail = dict(brake_state="stopped", tracking_clear=True, tube=.005)
    if case == "rest":
        detail["brake_state"] = "refused"
    if case == "unknown":
        del detail["tracking_clear"]
    if case == "contact":
        detail["contact_detector"] = {"err": .01}
    if case == "missed":
        detail["carry_hold_missed"] = True
    why = "guard_stop" if case == "collision" else "tube_exit"
    stop = dict(ok=False, reason=why, detail=detail, request="initial")
    op = "T d .2,0,0 keep" + (" | T d .1,0,0" if case == "multiple" else "") + " obj=part"
    p = local_port([op], case if case in ("shadow", "off") else "active",
                   [stop, stop if case == "twice" else {}])
    rb = p.h.rb
    if case == "velocity":
        rb.joint_vel = lambda: np.full(7, .4)
    if case == "load":
        p.motion.gripper_command = "close"
    def execute(segment):
        result = p.run_segment(segment)
        receipt = rb.step_ledger.receipts[-1]
        receipt.post_status = "ok" if result["ok"] else why
        receipt.measured = tuple(rb.q())
        if case == "ack":
            receipt.acknowledged = False
        rb.eef_pose = lambda: (np.eye(3), np.array([.001 if case == "progress" else .08, 0., .1]))
        return result
    p.motion.run_segment = execute
    assert run_episode(p, p.capture()) == ("unreconciled_command" if case == "ack" else "blocked")
    assert len(p.sent) == (2 if case in ("pass", "twice", "multiple") else 1)
    if len(p.sent) == 2:
        # Only the executed candidate (wire index 0) resumes. An untried peer stays as sent.
        plan = p.sent[1]
        assert plan["_eligible_indices"] == [0] and plan["candidates"][1:] == p.sent[0]["candidates"][1:]
        goal = plan["candidates"][0]
        assert goal["skill"] == "move_to_pose" and goal["xyz_m"] == [.2, 0., .1]
        assert goal["quaternion_wxyz"] == [1., 0., 0., 0.]
        assert p.h.ledger[-1]["actions"] == 2
        assert p.h.ledger[-1]["status"] == ("interrupted" if case == "twice" else "succeeded")
        assert [event for event, _ in p.details].count("v2_attempt") == 1
