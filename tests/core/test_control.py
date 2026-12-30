"""Adversarial tests at the sole native command admission boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.steps import StepCommitGate, StepLedger, hardware_fault, issue_step


class Drive(StepCommitGate):
    def _wire(self, cmd):
        return cmd.wire

    def _predict(self, cmd):
        return np.full(7, cmd.wire[0])

    def _send(self, cmd, phase):
        issue_step(self.robot, cmd.wire, self.robot.transport, phase)


def rig():
    rb = SimpleNamespace(steps=0, step_ledger=StepLedger(), q=lambda: np.zeros(9),
                         episode_id="test", step_queue=2, step_segment_id="S1",
                         step_candidate_index=4, transport=lambda: None)
    return rb, Drive(rb), SimpleNamespace(wire=np.array([.1, .2]), grip=1.)


def test_bound_transport_rejects_bypass_and_duplicate_owners():
    rb, gate, cmd = rig()
    rb.step_ledger.bind(gate)
    sent = []
    rb.transport = lambda: sent.append(True)
    with pytest.raises(RuntimeError, match="admission"):
        issue_step(rb, cmd.wire, rb.transport, "contact")
    with pytest.raises(RuntimeError, match="owner"):
        Drive(rb).commit_one(cmd, "gripper")
    with pytest.raises(RuntimeError, match="owner"):
        rb.step_ledger.bind(Drive(rb))
    assert sent == [] and rb.step_ledger.receipts == []
    assert gate.commit_one(cmd, "contact").ok
    assert sent == [True] and len(rb.step_ledger.receipts) == 1


def test_hooks_are_single_use_and_checked_against_the_wire():
    rb, gate, cmd = rig()
    rb.step_pre = lambda phase, cmd, q: cmd.wire.fill(.5)
    result = gate.commit_one(cmd, "contact")
    assert result.reason == "stale_step_prediction" and not result.executed
    assert not rb.steps and rb.step_ledger.receipts == []
    rb.step_pre = lambda *args: ("blocked", {})
    assert not gate.commit_one(cmd, "brake").executed
    rb.max_steps = 0
    assert gate.commit_one(cmd, "safe_wait").reason == "step_budget"
    assert not rb.steps and not rb.step_ledger.receipts


@pytest.mark.parametrize("where", ["pts_site", "oid"])
def test_geometry_and_material_identity_are_part_of_the_entry(where):
    from reham.execution.control import retry_entry, retry_valid
    rb, _, _ = rig()
    load = SimpleNamespace(pts_site=np.zeros((4, 3)), oid=3)
    motion = SimpleNamespace(h=SimpleNamespace(checker=SimpleNamespace(attached=load)), rb=rb)
    entry = retry_entry(motion)
    assert retry_valid(motion, entry, "obstacle_clearance", {})
    if where == "oid":
        load.oid = 4
    else:
        getattr(load, where)[0, 2] += .001
    assert not retry_valid(motion, entry, "obstacle_clearance", {})


def test_one_observation_after_execution_even_on_measured_stop():
    rb, gate, cmd = rig()
    ticks = []
    rb.after_step = lambda: ticks.append(rb.steps)
    rb.step_post = lambda phase, cmd: ("obstacle_clearance", {"body": "palm"})
    result = gate.commit_one(cmd, "review_hold")
    assert result.executed and not result.ok and ticks == [1]
    event, = rb.step_ledger.receipts
    assert (event.episode, event.queue, event.segment, event.candidate) == ("test", 2, "S1", 4)
    assert event.acknowledged and event.post_status == result.reason
    np.testing.assert_allclose(event.predicted, .1)
    assert rb._active_admission is rb._step_ticket is None


@pytest.mark.parametrize("actual", [0, 1])
def test_unacknowledged_terminal_step_is_never_retried(actual):
    rb, gate, cmd = rig()
    def interrupt():
        raise EOFError()
    rb.transport = interrupt
    with pytest.raises(EOFError):
        gate.commit_one(cmd, "gripper")
    event, = rb.step_ledger.receipts
    assert event.executed is None and event.interrupted and not event.acknowledged
    assert hardware_fault(rb) == "unreconciled_command"
    with pytest.raises(RuntimeError, match="acknowledgement"):
        gate.commit_one(cmd, "gripper")
    assert len(rb.step_ledger.receipts) == 1
    rb.step_ledger.reconcile_terminal(actual)
    assert event.executed == bool(actual)
    assert not event.acknowledged and not rb.steps


@pytest.mark.parametrize("mode", ["refused", "invalid", "postcheck", "ok"])
def test_only_a_valid_open_acknowledgement_changes_ownership(mode):
    rb, gate, cmd = rig()
    cmd.grip = -1.
    opened = []
    if mode == "invalid":
        rb.q = lambda: np.full(9, np.nan if rb.steps else 0.)
    result = gate.commit_one(cmd, "gripper",
                             pre=lambda q: ("blocked", {}) if mode == "refused" else None,
                             post=lambda: ("guard_stop", {}) if mode == "postcheck" else None,
                             on_ack=lambda: opened.append(rb.steps))
    assert opened == ([1] if mode in ("postcheck", "ok") else [])
    assert result.executed == (mode != "refused")
    assert result.ok == (mode == "ok")


@pytest.mark.parametrize("mode", ["measured_pose", "posture", "joint_vel", "prediction"])
def test_pre_hook_cannot_change_state_or_nullspace_and_still_issue(mode):
    rb, gate, cmd = rig()
    measured = np.zeros(9)
    velocity = np.zeros(9)
    rb.q = lambda: measured
    rb.joint_vel = lambda: velocity
    cmd.posture = np.zeros(7)
    def stale(phase, command, predicted):
        if mode == "posture":
            command.posture[-1] += .004
        elif mode == "prediction":
            predicted[0] -= .02
        elif mode == "joint_vel":
            velocity[4] += .1
        else:
            measured[3] += .001
    rb.step_pre = stale
    result = gate.commit_one(cmd, "trajectory")
    assert result.reason == "stale_step_prediction"
    assert not result.executed and not rb.step_ledger.receipts


def test_refreshed_clearance_cannot_waive_a_new_obstacle_or_reuse_the_old_gap():
    from reham.execution.recovery import SegmentClearance
    measured = np.r_[np.zeros(7), .03, -.03]
    rb = SimpleNamespace(steps=1, q=lambda: measured)
    first = SimpleNamespace(step=0)
    motion = SimpleNamespace(rb=rb, frames=(first,), h=SimpleNamespace(held=None))
    motion._contact_checker = lambda: first.step
    motion._refresh = lambda: setattr(first, "step", rb.steps)
    def clear(step, exclude, q, finger):
        row = (.020 if not step else .002, np.zeros(3), .005)
        return {"palm": row, "finger": (finger, row[1], .002)} if step else {"palm": row}
    motion._contact_clearances = clear
    motion._contact_obstacle = lambda *args: "obstacle_clearance"
    monitor = SegmentClearance(motion)
    assert monitor.check(None, measured[:7], measured[:7])[0] == "obstacle_clearance"
    assert monitor.initial["palm"][0] == .020 and "finger" not in monitor.initial
    measured[7:] = [.039, -.039]
    motion._contact_obstacle = lambda *args: None
    monitor.check(None, measured[:7], measured[:7], measured[:7])
    assert monitor.previous["finger"][0] == .039


def test_coast_comparison_never_credits_noise_or_an_unseen_body():
    from reham.execution.recovery import coast_baseline

    def row(v):
        return (v, np.zeros(3), .005)
    last = {"arm": row(-.002), "palm": row(-.004)}
    drift = {"arm": row(-.003), "palm": row(-.003), "finger": row(-.005)}
    trial = {"arm": row(-.00295), "palm": row(-.002), "finger": row(-.004)}
    baseline = coast_baseline(trial, drift, last)
    assert baseline["arm"] is last["arm"]       # 50 micrometres is noise
    assert baseline["palm"] is last["palm"]     # drift already improves on measured
    assert baseline["finger"] is trial["finger"]
    trial["arm"] = row(-.0027)
    assert coast_baseline(trial, drift, last)["arm"] is drift["arm"]


@pytest.mark.parametrize("outcome", ["stop", "no_path"])
def test_shared_transit_feeds_back_only_the_candidate_it_executed(outcome):
    """A stop names TRACE's executed endpoint and its target, and a local replan resumes only that endpoint.
    Without a selection nothing is named."""
    from reham.execution.engine import execute_segment
    from reham.execution.local import LocalController
    from reham.execution.steps import StepReceipt

    pose, calls, decisions = np.zeros(3), [], []
    rb = SimpleNamespace(steps=0, step_candidate_index=None, eef_pose=lambda: (np.eye(3), pose.copy()),
                         q=lambda: np.zeros(9), joint_vel=lambda: np.zeros(9), step_ledger=StepLedger(),
                         episode_id="test", step_queue=2)
    targets = ([.1, 0., .2], [.2, 0., .2], [.3, 0., .2])

    def transit(goals, name, **kw):
        calls.append([goal[0] for goal in goals])  # wire indices, never remapped
        if outcome == "no_path":
            return False, "no_path", {}
        rb.step_candidate_index = goals[-1][0]  # TRACE's execute() names the endpoint it runs
        for status in ("ok", "tube_exit"):
            rb.steps += 1
            rb.step_ledger.receipts.append(StepReceipt(
                rb.steps, 2, "S1", rb.step_candidate_index, "trajectory", (0.,), executed=True, acknowledged=True,
                post_status=status, episode="test", measured=tuple(rb.q())))
        pose[:] = [.15, 0., .1]
        return False, "tube_exit", dict(request="r1", detail=dict(tracking_clear=True, brake_state="stopped",
                                                                  tube=.01))

    motion = SimpleNamespace(rb=rb, h=SimpleNamespace(held=None), _transit=transit, gripper_command="open",
                             bridge=SimpleNamespace(site_rotation=lambda quat: np.eye(3)))
    segment = dict(id="S1", object=None, checkpoint="none", candidates=[
        dict(skill="move_to_pose", profile="transit", gripper="keep", xyz_m=t, quaternion_wxyz=None)
        for t in targets])
    result = execute_segment(motion, segment)
    if outcome == "no_path":
        assert result["candidate"] is None and "target_xyz_m" not in result
        assert [r["candidate"] for r in result["rejections"]] == [0, 1, 2]
        return
    assert result["candidate"] == 2 and result["target_xyz_m"] == [.3, 0., .2]
    assert result["actions"] == 2 and "rejections" not in result

    def capture():
        frames = type("Frames", (dict,), {})(wrist=SimpleNamespace(q=rb.q()))
        frames.step = rb.steps
        return frames

    session = SimpleNamespace(
        h=SimpleNamespace(rb=rb, held=None, log=lambda event, **kw: decisions.append(kw["reason"])),
        motion=motion, policy=SimpleNamespace(local_control="active"), budget=SimpleNamespace(stop=lambda: None),
        capture=capture, observe=lambda frames: None,
        protocol=SimpleNamespace(pose_wxyz=lambda R, p: [*p, 1., 0., 0., 0.]))
    local, entry = LocalController(session), (np.eye(3), np.zeros(3))
    assert local.replan(segment, dict(result, candidate=None), 0, entry) is None
    plan = local.replan(segment, result, 0, entry)
    assert decisions == ["ambiguous_transit", "stopped_after_tracking_deviation"]
    assert plan["_eligible_indices"] == [2] and plan["candidates"][:2] == segment["candidates"][:2]
    assert plan["candidates"][2]["xyz_m"] == [.3, 0., .2]
    assert execute_segment(motion, plan)["candidate"] == 2
    assert calls == [[0, 1, 2], [2]]
