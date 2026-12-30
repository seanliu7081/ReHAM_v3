"""Unit and controller-integration tests for bilateral jaw-centering grasp seating."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from reham.execution.close_gate import EMPTY_GAP_M, CloseMotionGate
from reham.execution.grasp_seating import JawCenteringController, JawCenteringParams
from reham.robots.droid.close_gate import TipAdvance
from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel

_CP_SPEC = importlib.util.spec_from_file_location(
    "_contact_plant_gs", Path(__file__).resolve().parents[1] / "droid" / "contact_plant.py"
)
_cp = importlib.util.module_from_spec(_CP_SPEC)
_CP_SPEC.loader.exec_module(_cp)
DT, EFF, FINE, KP, KD, P_A, SUB = _cp.DT, _cp.EFF, _cp.FINE, _cp.KP, _cp.KD, _cp.P_A, _cp.SUB
WallPlant, make_motion, make_robot, start_pose = _cp.WallPlant, _cp.make_motion, _cp.make_robot, _cp.start_pose


@pytest.fixture(scope="module")
def droid_fixture():
    rm = DroidRobotModel()
    cm = DroidControllerModel(rm)
    q0 = start_pose(rm, P_A)
    return rm, cm, q0


def test_site_frame_jaw_and_approach_axes_match_robot_geometry(droid_fixture):
    rm, _, q0 = droid_fixture
    rb = make_robot(rm, WallPlant(rm, q0))
    R, p = rb.eef_pose()
    geom = rm.gripper_geometry(q0)
    # In site frame (R, p), +Z = R[:, 2] is approach (origin centered on pads, tips at +tip_z > 0)
    # and +X = R[:, 0] is jaw opening/closing (finger spread finger_x_open >> finger_y).
    assert geom["tip_z"] > 0.0 and geom["pad_z"][1] > geom["pad_z"][0]
    assert TipAdvance.of(rm).max_advance > 0.010
    assert geom["finger_x_open"] > 2.5 * geom["finger_y"]
    assert abs(float(R[:, 0] @ R[:, 2])) < 1e-12
    assert np.linalg.norm(R[:, 0]) == pytest.approx(1.0)
    assert np.linalg.norm(R[:, 2]) == pytest.approx(1.0)
    assert p.shape == (3,)


def test_jaw_centering_window_deadband_sign_step_and_envelope():
    open_gap = 0.0847
    f0 = np.array([0.5, -0.3, 1.0])
    jaw_axis = np.array([0.0, 1.0, 0.0])
    ctrl = JawCenteringController(open_gap, f0, jaw_axis)

    # Outside active closing window: too open, too close to empty stop, or already seated
    assert not ctrl.in_closing_window(open_gap - 0.0005)
    assert not ctrl.in_closing_window(EMPTY_GAP_M + 0.0015)
    assert not ctrl.in_closing_window(0.045, seated=True)
    assert ctrl.in_closing_window(0.045, seated=False)

    assert ctrl.propose(open_gap - 0.0002, f0 + np.array([0.0, -5.0, 0.0])) == 0.0
    assert ctrl.propose(EMPTY_GAP_M + 0.001, f0 + np.array([0.0, -5.0, 0.0])) == 0.0
    assert not ctrl.staged

    # Inside window, within 0.35 N deadband -> zero shift
    assert ctrl.propose(0.050, f0 + np.array([0.0, -0.34, 0.0])) == 0.0
    assert not ctrl.staged and ctrl.detail_fields() == {}

    # +X jaw pad contacts heavy rigid object on +jaw_axis side first:
    # pad pushes object in -jaw_axis (arm-on-hand df @ jaw_axis = -4.2 N < -0.35 N),
    # object pushes hand in +jaw_axis -> hand yields in +jaw_axis (+0.002 m/tick max)!
    u1 = ctrl.propose(0.050, f0 + np.array([0.0, -4.2, 0.0]))
    assert ctrl.staged
    assert u1 == pytest.approx(0.002)
    np.testing.assert_allclose(ctrl.offset_world, np.array([0.0, 0.002, 0.0]))
    assert ctrl.detail_fields() == {"jaw_centered_mm": 2.0}

    # Accumulate up to +0.012 m envelope cap
    for _ in range(10):
        ctrl.propose(0.045, f0 + np.array([0.0, -6.0, 0.0]))
    assert ctrl.u_jaw == pytest.approx(0.012)
    assert ctrl.detail_fields() == {"jaw_centered_mm": 12.0}

    # Opposite (-jaw_axis) finger contact shifts u_jaw toward -0.012 m
    ctrl_neg = JawCenteringController(open_gap, f0, jaw_axis, JawCenteringParams())
    for _ in range(10):
        ctrl_neg.propose(0.045, f0 + np.array([0.0, +6.0, 0.0]))
    assert ctrl_neg.u_jaw == pytest.approx(-0.012)
    assert ctrl_neg.detail_fields() == {"jaw_centered_mm": 12.0}

    # Monotonic bilateral latch prevents EMA-lag limit-cycle oscillation once opposing pad touches or gap upticks
    ctrl_ema = JawCenteringController(open_gap, np.zeros(3), jaw_axis)
    for g in (0.076, 0.072, 0.068, 0.0662):
        ctrl_ema.propose(g, np.array([0.0, -0.60, 0.0]))
    u_seated = ctrl_ema.u_jaw
    assert u_seated > 0.003
    # Lagged force still negative when opposing pad forces a 0.2 mm gap uptick -> latches cleanly at u_seated!
    assert ctrl_ema.propose(0.0664, np.array([0.0, -0.55, 0.0])) == pytest.approx(u_seated)
    # Subsequent opposite force cannot drive a reverse limit cycle
    assert ctrl_ema.propose(0.0664, np.array([0.0, +0.80, 0.0])) == pytest.approx(u_seated)


def test_close_motion_gate_composes_lateral_offset_orthogonally():
    tip = TipAdvance.of()
    entry_p = np.array([0.45, 0.0, 0.20])
    approach = np.array([0.0, 0.0, -1.0])
    gate = CloseMotionGate(tip.open_gap, entry_p, approach, tip)
    for n in range(7):
        gate.update(n, tip.open_gap, entry_p)
    assert gate.retreating and gate.rise > 0.0

    # Any accidental axial component is stripped so fingertip rise geometry stays invariant.
    gate.set_lateral_offset(np.array([0.006, -0.003, 0.050]))
    np.testing.assert_allclose(gate.lateral_offset, np.array([0.006, -0.003, 0.0]))
    expected = entry_p - gate.rise * approach + np.array([0.006, -0.003, 0.0])
    np.testing.assert_allclose(gate.target(), expected)
    np.testing.assert_allclose(gate.target(include_lateral=False), entry_p - gate.rise * approach)
    assert gate.measured_rise(expected) == pytest.approx(gate.rise)


class OffCenterBlockClosePlant:
    """CPU joint-PD + linkage plant with a rigid heavy block of width 40 mm offset along site +X."""

    def __init__(self, rm: DroidRobotModel, q0: np.ndarray, block_offset_x_m: float = 0.006, block_width_m: float = 0.040):
        self.rm = rm
        self.M = np.asarray(rm._eff_inertia, dtype=float)
        self.data = type("Data", (), {
            "joint_pos": np.r_[q0, 0.0][None].astype(float),
            "joint_vel": np.zeros((1, 8), dtype=float),
            "applied_torque": np.zeros((1, 8), dtype=float),
        })()
        R0, p0 = rm.site_pose(rm.full_q(q0[None]))
        self.jaw_axis = R0[0][:, 0].copy()
        self.p0 = p0[0].copy()
        self.block_center_x = float(block_offset_x_m)
        self.half_w = 0.5 * float(block_width_m)

    def step(self, action):
        rm, M = self.rm, self.M
        q_cmd = np.asarray(action[0, :7].numpy(), dtype=float)
        closing = float(action[0, 7]) > 0.5
        q = self.data.joint_pos[0, :7].copy()
        qd = self.data.joint_vel[0, :7].copy()
        theta = float(self.data.joint_pos[0, 7])

        # Advance finger linkage toward closed while respecting both faces of the rigid block.
        qf0 = rm.full_q(q[None], rm.f_eff_from_theta(theta))
        _, p_cur = rm.site_pose(qf0)
        hand_x = float((p_cur[0] - self.p0) @ self.jaw_axis)
        if closing:
            theta_trial = min(rm.theta_max, theta + 0.065)
        else:
            theta_trial = max(0.0, theta - 0.08)
        gap_trial = float(rm.opening_from_theta(theta_trial)) if closing else float(rm.opening_from_theta(0.0))
        # Pad positions along jaw_axis relative to p0: hand_x - gap/2 and hand_x + gap/2
        left_face = self.block_center_x - self.half_w
        right_face = self.block_center_x + self.half_w
        pen_right = max(0.0, right_face - (hand_x + 0.5 * gap_trial))
        pen_left = max(0.0, (hand_x - 0.5 * gap_trial) - left_face)

        # If both pads contact the block, the gap stops at the block width; if only one pad contacts,
        # the stiff block pushes that pad outward on the hand while resisting closure!
        if closing and pen_right > 0.0 and pen_left > 0.0:
            # Seated bilaterally on the 40 mm block
            gap_eff = 2.0 * self.half_w
            theta_next = float(rm.theta_from_finger(0.5 * gap_eff - rm._pad_offset))
            f_ext_jaw = 0.0
        elif closing and (pen_right > 0.0 or pen_left > 0.0):
            # Unilateral contact: linkage advances partially while exerting outward reaction on the hand
            pen = pen_right - pen_left  # >0 when +X pad hits right_face -> pushes hand in +jaw_axis
            f_ext_jaw = float(np.clip(1800.0 * pen, -14.0, 14.0))
            min_gap_allowed = 2.0 * max(abs(right_face - hand_x), abs(hand_x - left_face), self.half_w)
            gap_clamped = max(gap_trial, min_gap_allowed - 0.0025)
            theta_next = float(rm.theta_from_finger(0.5 * gap_clamped - rm._pad_offset))
        else:
            theta_next = theta_trial if closing else 0.0
            f_ext_jaw = 0.0

        F_ext = f_ext_jaw * self.jaw_axis
        h = DT / SUB / FINE
        tau_report = None
        for s in range(SUB):
            if s == SUB - 1:
                tau_report = np.clip(KP * (q_cmd - q) - KD * qd, -EFF, EFF)
            for k in range(FINE):
                if k % 8 == 0:
                    qf = rm.full_q(q[None])
                    Rb, Pb = rm.fk(qf)
                    J = rm.jacobian(qf, Rb, Pb)[0]
                tau = np.clip(KP * (q_cmd - q) - KD * qd, -EFF, EFF) + J[:3].T @ F_ext
                qd = (qd + h * (tau + KD * qd) / M) / (1.0 + h * KD / M)
                q = q + h * qd

        self.data.joint_pos[0, :7] = q
        self.data.joint_pos[0, 7] = theta_next
        self.data.joint_vel[0, :7] = qd
        self.data.applied_torque[0, :7] = tau_report
        return None, None, False, False, {}


def test_servo_close_yields_laterally_to_center_jaws_on_off_center_object(droid_fixture):
    rm, cm, q0 = droid_fixture
    plant = OffCenterBlockClosePlant(rm, q0, block_offset_x_m=0.006, block_width_m=0.040)
    rb = make_robot(rm, plant)
    motion = make_motion(rm, cm, rb)
    R0, p0 = rb.eef_pose()

    action = dict(skill="set_gripper", gripper="close", profile="contact")
    ok, reason, detail = motion._contact(action, R0, p0, "heavy_block")

    assert ok and reason == "stable_gap"
    p_end = rb.eef_pose()[1]
    lateral_shift_m = float((p_end - p0) @ R0[:, 0])
    # Hand shifted positively along +X jaw axis toward the +6 mm off-center block!
    assert lateral_shift_m > 0.003
    assert "jaw_centered_mm" in detail and detail["jaw_centered_mm"] >= 3.0
    assert rb.finger_opening() == pytest.approx(0.040, abs=0.002)


def test_servo_close_falls_back_to_zero_shift_when_obstacle_preview_rejects(droid_fixture):
    rm, cm, q0 = droid_fixture
    plant = OffCenterBlockClosePlant(rm, q0, block_offset_x_m=0.006, block_width_m=0.040)
    rb = make_robot(rm, plant)
    motion = make_motion(rm, cm, rb)
    motion._refresh = lambda: None
    R0, p0 = rb.eef_pose()

    # Reject any predicted lateral excursion > 0.4 mm from entry_p along jaw axis, while allowing stationary hold.
    def strict_lateral_obstacle(checker, exclude, measured, initial, previous, at):
        arm_pt = measured["arm"][1]
        init_pt = initial["arm"][1]
        if np.linalg.norm(arm_pt - init_pt) > 0.0004:
            return {"body": "palm", "clearance_m": 0.001}
        return None

    def arm_tracking_clearances(checker, exclude, q, finger):
        _, site_p = rm.site_pose(rm.full_q(np.asarray(q, float)[None, :7]))
        return {
            "arm": (0.002, site_p[0], 0.005),
            "palm": (0.002, site_p[0], 0.003),
        }

    motion._contact_clearances = arm_tracking_clearances
    motion._contact_obstacle = strict_lateral_obstacle

    # Force a clean rapid closure after 8 ticks so F0 backoff does not lift into the artificial 0.4 mm box
    orig_step = plant.step
    def closing_step(action):
        res = orig_step(action)
        if rb.steps >= 2:
            plant.data.joint_pos[0, 7] = float(rm.theta_from_finger(0.5 * 0.040 - rm._pad_offset))
        return res
    plant.step = closing_step

    action = dict(skill="set_gripper", gripper="close", profile="contact")
    ok, reason, detail = motion._contact(action, R0, p0, "boxed_block")

    assert ok and reason == "stable_gap"
    assert "jaw_centered_mm" not in detail
    # Every admitted command held the exact unshifted entry target p0 (zero lateral command shift).
    np.testing.assert_allclose(rb.last_goal[1], p0, atol=1e-9)
