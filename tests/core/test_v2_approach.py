"""Fresh calibrated depth and acknowledged movement are needed to omit the model review."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.approach import assess_approach
from reham.execution.payload import GripperSweep, measured_gap
from reham.execution.review import ReviewMotion
from reham.execution.steps import StepLedger, StepReceipt
from reham.geometry import rot_z
from reham.perception.frames import Frame


@pytest.fixture
def approach():
    R = rot_z(.4) @ np.diag([1., -1., -1.])
    p = np.array([.15, .13, .1])
    q = np.r_[np.zeros(7), .04, -.04]
    rb = NS(steps=4, step_segment_id="part", step_queue=1, episode_id="test", grip_cmd=-1.,
            q=lambda: q, measured_opening=lambda q, **kw: measured_gap(q, 0., **kw),
            joint_vel=lambda: np.zeros(9), eef_pose=lambda: (R, p),
            wrench=lambda: (np.zeros(3), np.zeros(3)))
    rb.step_ledger = StepLedger([
        StepReceipt(step, 1, "part", 0, "contact", tuple(q), executed=True, acknowledged=True,
                    post_status="ok", episode="test", measured=tuple(q))
        for step in range(1, rb.steps + 1)
    ])
    geom = dict(pad_inner_open=.04, pad_y=.008, pad_z=(-.012, .004), tip_z=.009,
                finger_y=.011, finger_x_open_tip=.061, finger_root_z=-.044)
    h = NS(rb=rb, gripper_geom=geom, held=None, checker=NS(attached=None), visual_table_z=0.)

    # Known planar patch at the measured grip site with a downward wrist camera.
    depth = np.full((96, 96), .30)
    depth[32:64, 28:68] = .20
    K = np.array([[200., 0., 48.], [0., 200., 48.], [0., 0., 1.]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p - .20 * R[:, 2]
    frame = Frame("wrist", np.zeros((*depth.shape, 3), np.uint8), depth, K, T,
                  np.zeros(depth.shape, bool), rb.steps, q.copy())
    motion = NS(h=h, rb=rb, gripper_command="open", gap_floor=None, frames=(frame,),
                _support_planes=ReviewMotion._support_planes, _contact_checker=lambda: h.checker,
                _contact_clearances=lambda *args: {"palm": (.003, p, .003)},
                gripper_sweep=lambda a, b: GripperSweep.from_curve(a, b, [0., .08], [.004, .004]))
    session = NS(h=h, motion=motion, protocol=NS(active_anchors={"top": {"xyz_m": p.tolist()}}))
    delta = .004 * R[:, 2]
    action = dict(skill="move_to_pose", profile="contact", gripper="keep", anchor_id="top",
                  xyz_m=(p + delta).tolist(), offset_xyz_m=delta.tolist())
    segment = dict(id="part", candidates=[action], object="red_part", checkpoint="none")
    successor = dict(object="red_part", candidates=[dict(skill="set_gripper", gripper="close", profile="contact")])
    result = dict(ok=False, actions=4, reason="segment_stall", target_xyz_m=action["xyz_m"],
                  entry_rotation=R.tolist(), entry_xyz_m=(p - .05 * R[:, 2]).tolist(),
                  force_change_world_N=[1., 0., 0.],
                  brake=dict(brake_state="stopped", brake_ticks=0, stop_speed_rad_s=.01))
    return session, segment, action, result, successor


@pytest.mark.parametrize("reason", ["segment_stall", "contact_timeout", "obstacle_clearance"])
def test_already_aligned_uses_current_pose_without_sending_or_rewriting(approach, reason):
    s, _, _, result, _ = approach
    result.update(reason=reason)
    if reason == "obstacle_clearance":
        result.update(body="palm", clearance_m=.002)
    original = json.dumps(approach[1:])
    evidence = assess_approach(*approach)
    assert evidence["allow"] and evidence["reason"] == "within_capture_region"
    assert evidence["residual_m"] == pytest.approx([0., 0., .004])
    assert min(evidence["pad_margin_m"]) > 0
    json.dumps(evidence, allow_nan=False)
    assert original == json.dumps(approach[1:])
    assert s.h.rb.steps == len(s.h.rb.step_ledger.receipts) == 4


def test_same_error_rejected_with_shorter_pad_or_tighter_opening(approach):
    s, _, _, _, _ = approach
    s.h.gripper_geom["pad_z"] = (-.004, .004)
    assert assess_approach(*approach)["reason"] == "outside_pad_margin"
    s.h.gripper_geom.update(pad_z=(-.012, .004), pad_inner_open=.020)
    s.h.rb.q()[7:] = [.020, -.020]
    s.motion.frames[0].q[:] = s.h.rb.q()
    s.h.rb.step_ledger.receipts[-1].measured = tuple(s.h.rb.q())
    assert assess_approach(*approach)["reason"] == "insufficient_aperture"


def test_curved_linkage_needs_contact_at_predicted_pad_depth(approach):
    session = approach[0]
    session.motion.gripper_sweep = lambda a, b: GripperSweep.from_curve(a, b, [0., .04, .08], [.020, .020, .004])
    assert assess_approach(*approach)["reason"] == "insufficient_opposing_depth"


def test_actual_linkage_can_complete_close_without_hitting_support(approach):
    from reham.robots.droid.droid_model import DroidRobotModel
    session = approach[0]
    model = DroidRobotModel()
    session.motion.gripper_sweep = model.gripper_sweep
    session.h.gripper_geom = model.gripper_geometry(model.init_q7)
    session.h.rb.measured_opening = lambda q, **kw: measured_gap(q, model._pad_offset, **kw)
    assert assess_approach(*approach)["allow"]
    # The open finger tips clear the table, but the curved sweep can hit it.
    session.h.visual_table_z = .075
    assert assess_approach(*approach)["reason"] == "support_in_sweep"


@pytest.mark.parametrize("failure", ["empty", "masked", "stale", "moved", "ambiguous", "off_center", "anchor_lost",
                                     "anchor_changed", "orientation", "held", "sliding", "wrench", "load", "brake",
                                     "receipt", "postcheck", "pending", "zero_motion", "hardware", "checkpoint",
                                     "intervention", "finger", "overlap", "different_object", "no_close", "no_name",
                                     "refreshed_obstacle", "receipt_mismatch", "foreign_anchor", "table_unknown"])
def test_unsafe_or_ambiguous_evidence_preserves_handoff(approach, failure):
    s, seg, act, result, successor = approach
    rb, frame = s.h.rb, s.motion.frames[0]
    if failure == "empty":
        frame.depth.fill(.30)
    elif failure == "masked":
        frame.robot_mask[:] = True
    elif failure == "stale":
        frame.step -= 1
    elif failure == "moved":
        frame.q[0] += .003
    elif failure == "ambiguous":
        frame.depth[:, 40:56] = .30
        del act["anchor_id"]
    elif failure == "off_center":
        frame.depth[:, :48] = .30
    elif failure == "anchor_lost":
        act["offset_xyz_m"][0] -= .03
        s.protocol.active_anchors["top"]["xyz_m"][0] += .03
    elif failure == "anchor_changed":
        s.protocol.active_anchors.clear()
    elif failure == "orientation":
        result["entry_rotation"] = (rot_z(.3) @ result["entry_rotation"]).tolist()
    elif failure == "held":
        s.h.held = 42
    elif failure == "sliding":
        rb.joint_vel = lambda: np.full(9, .06)
    elif failure == "wrench":
        rb.wrench = lambda: (np.array([0., 30., 0.]), np.zeros(3))
    elif failure == "load":
        result["force_change_world_N"][0] = 12.
    elif failure == "brake":
        result["brake"]["brake_state"] = "interrupted"
    elif failure == "receipt":
        rb.step_ledger.receipts[0].acknowledged = False
    elif failure == "postcheck":
        rb.step_ledger.receipts[-1].post_status = "obstacle_clearance"
    elif failure == "pending":
        rb.step_ledger.pending = rb.step_ledger.receipts[-1]
    elif failure == "zero_motion":
        result["actions"] = 0
    elif failure == "hardware":
        rb.q()[0] = np.nan
    elif failure == "checkpoint":
        seg["checkpoint"] = "observe"
    elif failure == "intervention":
        result["reason"] = "guard_stop"
    elif failure == "finger":
        result.update(reason="obstacle_clearance", body="finger", clearance_m=.001)
    elif failure == "overlap":
        result.update(reason="obstacle_clearance", body="palm", clearance_m=0.)
    elif failure == "different_object":
        successor["object"] = "green_part"
    elif failure == "no_close":
        successor["candidates"][0]["gripper"] = "open"
    elif failure == "refreshed_obstacle":
        result.update(reason="obstacle_clearance", body="arm", clearance_m=.003)
        s.motion._contact_clearances = lambda *args: {"palm": (-.001, None, .003)}
    elif failure == "receipt_mismatch":
        rb.step_ledger.receipts[-1].measured = tuple(rb.q() + .01)
    elif failure == "foreign_anchor":
        s.protocol.active_anchors["top"]["target_object"] = "yellow_part"
    elif failure == "table_unknown":
        s.h.visual_table_z = np.nan
    elif failure == "no_name":
        seg["object"] = successor["object"] = ""
    else:
        raise AssertionError(failure)
    evidence = assess_approach(*approach)
    assert not evidence["allow"], evidence
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize("mode", ["off", "shadow", "active"])
def test_measured_approach_at_queue_boundary(approach, mode):
    from reham.execution.local import LocalController
    from reham.perception.frames import FrameSet

    s, segment, action, result, successor = approach
    entry = (np.array(result.pop("entry_rotation")), np.array(result.pop("entry_xyz_m")))
    action.update(skill="move_relative", anchor_id=None, xyz_m=(np.array(action["xyz_m"]) - entry[1]).tolist())
    events, observations = [], []
    frames = FrameSet(["wrist"], s.motion.frames, dt_s=.05)
    s.policy = NS(local_control=mode)
    s.h.log = lambda event, **kwargs: events.append((event, kwargs))
    s.budget = NS(stop=lambda: None)
    s.capture = lambda: frames
    s.observe = lambda frames: observations.append(frames.step)
    controller = LocalController(s)
    proceed, evidence = controller.continuation(segment, action, result, successor, set(), entry)
    assert proceed is (mode == "active")
    assert s.h.rb.steps == 4
    if mode == "off":
        assert not events and not observations and evidence is None
    else:
        assert evidence["allow"]
        assert observations == [4]
        assert events[0][0] == "v2_decision"
        assert events[0][1]["kind"] == "approach"
