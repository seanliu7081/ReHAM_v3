"""Unit and controller-integration tests for 6D wrench admittance, anti-creep, brake, and lift-torque diagnostics."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reham.contracts import InertialLoadState
from reham.execution.wrench_admittance import (
    CreepProgressWatchdog,
    RotationalAdmittanceController,
    compute_accel_scale,
    compute_heavy_end_direction,
    estimate_lift_load,
    read_wrench_6d,
)
from reham.geometry import rot_err, rotvec_to_mat
from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel
from reham.robots.droid.motion import Executor
from reham.world.scene import FREE, SceneMap

_CP_SPEC = importlib.util.spec_from_file_location(
    "_contact_plant_wa", Path(__file__).resolve().parents[1] / "droid" / "contact_plant.py"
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


def test_read_wrench_6d_handles_mocks_sensorless_and_observer_unmixing(droid_fixture):
    rm, _, q0 = droid_fixture
    # Missing wrench()
    f, tau, ok = read_wrench_6d(SimpleNamespace())
    assert not ok and not f.any() and not tau.any()

    # RuntimeError on disabled wrist F/T sensor
    def disabled():
        raise RuntimeError("disabled")

    f, tau, ok = read_wrench_6d(SimpleNamespace(sensorless=True, wrench=disabled))
    assert not ok and not f.any() and not tau.any()

    # Direct 2-tuple sensor
    f_in, tau_in = np.array([1.0, -2.0, 3.5]), np.array([0.4, -0.8, 0.2])
    f, tau, ok = read_wrench_6d(SimpleNamespace(sensorless=False, wrench=lambda: (f_in, tau_in)))
    assert ok
    np.testing.assert_allclose(f, f_in)
    np.testing.assert_allclose(tau, tau_in)

    # Joint-torque observer unmixing removes spurious pure-force-to-torque cross-talk
    rb = make_robot(rm, WallPlant(rm, q0))
    J = rm.jacobian(rb.q()[None])[0]
    rb._tau_ext_ema = J[:3].T @ np.array([0.0, 0.0, -22.0])
    rb._wrench_cached = np.linalg.solve(J @ J.T + (0.20 ** 2) * np.eye(6), J @ rb._tau_ext_ema)
    assert np.linalg.norm(rb.wrench()[1]) > 1.5  # raw coarse-damped torque > 1.5 N*m
    f_clean, tau_clean, ok = read_wrench_6d(rb, J=J)
    assert ok
    assert f_clean[2] == pytest.approx(-22.0, abs=0.5)
    assert np.linalg.norm(tau_clean) < 0.12  # well below 0.45 N*m admittance deadband!


def test_rotational_admittance_bounds_perpendicular_projection_decay_and_rollback():
    tau0 = np.array([0.1, -0.2, 0.05])
    ctrl = RotationalAdmittanceController(tau0)

    # Torque purely along commanded rotation axis when NOT constrained -> dtau_perp == 0 -> no admittance
    cmd_rot = np.array([0.0, 0.0, 0.30])
    dth = ctrl.update(tau0 + np.array([0.0, 0.0, 2.0]), cmd_rot, constrained=False)
    assert not ctrl.staged and np.linalg.norm(dth) == 0.0
    assert ctrl.detail_fields() == {}

    # Perpendicular reaction torque ||dtau_perp|| = 1.45 N*m (> 0.45 N*m deadband) around +X:
    # Arm-on-hand torque is +1.45 N*m -> external torque on hand is -1.45 N*m -> dtheta_adm moves in -X!
    # Excess = 1.0 N*m * 0.04 = -0.04 rad, clamped to -0.025 rad/step!
    dth = ctrl.update(tau0 + np.array([1.45, 0.0, 2.0]), cmd_rot, constrained=False)
    assert ctrl.staged
    np.testing.assert_allclose(dth, np.array([-0.025, 0.0, 0.0]), atol=1e-12)
    assert ctrl.detail_fields() == {"torque_released_rad": 0.025}

    # Verify Rg_eff relaxes target rotation toward -X (reducing reaction torque)
    Rg = np.eye(3)
    Rg_eff = ctrl.effective_rotation(Rg)
    np.testing.assert_allclose(rot_err(Rg_eff, Rg), np.array([-0.025, 0.0, 0.0]), atol=1e-12)

    # Rollback restores previous state on preview rejection
    rolled = ctrl.rollback_step()
    assert not ctrl.staged and np.linalg.norm(rolled) == 0.0 and ctrl.rejected_ticks == 1

    # Saturate norm at 0.35 rad under sustained constrained torque
    for _ in range(40):
        ctrl.update(tau0 + np.array([4.0, 0.0, 0.0]), np.zeros(3), constrained=True)
    assert np.linalg.norm(ctrl.dtheta_adm) <= 0.35 + 1e-12
    assert np.linalg.norm(ctrl.dtheta_adm) > 0.25

    # Zero torque applies leaky decay beta = 0.08 per step
    prev_norm = float(np.linalg.norm(ctrl.dtheta_adm))
    ctrl.update(tau0, np.zeros(3), constrained=False)
    assert np.linalg.norm(ctrl.dtheta_adm) == pytest.approx((1.0 - 0.08) * prev_norm, rel=1e-9)


def test_servo_rotational_admittance_relaxes_constrained_extraction(droid_fixture):
    rm, cm, q0 = droid_fixture
    R0, p0 = rm.site_pose(rm.full_q(q0[None]))
    R0, p0 = R0[0], p0[0]
    # Misaligned slot wants the hand tilted by -0.12 rad around world X during horizontal extraction
    R_slot = rotvec_to_mat(np.array([-0.12, 0.0, 0.0])) @ R0

    classTiltedSlotPlant = WallPlant(rm, q0)
    M = rm._eff_inertia

    def slot_step(action):
        q_cmd = np.asarray(action[0, :7].numpy(), dtype=float)
        q = classTiltedSlotPlant.data.joint_pos[0, :7].copy()
        qd = classTiltedSlotPlant.data.joint_vel[0, :7].copy()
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
                    Rs, _ = rm.site_pose(qf, Rb, Pb)
                    Rs = Rs[0]
                tau_slot_on_hand = 45.0 * rot_err(R_slot, Rs) - 1.5 * (J[3:] @ qd)
                tau = np.clip(KP * (q_cmd - q) - KD * qd, -EFF, EFF) + J[3:].T @ tau_slot_on_hand
                qd = (qd + h * (tau + KD * qd) / M) / (1.0 + h * KD / M)
                q = q + h * qd
        classTiltedSlotPlant.data.joint_pos[0, :7] = q
        classTiltedSlotPlant.data.joint_vel[0, :7] = qd
        classTiltedSlotPlant.data.applied_torque[0, :7] = tau_report
        return None, None, False, False, {}

    classTiltedSlotPlant.step = slot_step
    rb = make_robot(rm, classTiltedSlotPlant)
    motion = make_motion(rm, cm, rb)

    ok, reason, detail = motion._contact(
        {"skill": "move_relative", "profile": "contact"}, R0, p0 + np.array([0.0, 0.040, 0.0]), "mug"
    )
    assert ok and reason == "arrived"
    assert "torque_released_rad" in detail and detail["torque_released_rad"] >= 0.02
    R_end, p_end = rb.eef_pose()
    assert np.linalg.norm(p_end - (p0 + np.array([0.0, 0.040, 0.0]))) <= 0.0025
    # Final wrist orientation yielded closer to R_slot than rigid R0!
    assert np.linalg.norm(rot_err(R_slot, R_end)) < np.linalg.norm(rot_err(R_slot, R0))


def test_anti_creep_watchdog_unit_and_servo_integration(droid_fixture):
    wd = CreepProgressWatchdog()
    u = np.array([0.0, 0.0, 1.0])
    # 0.1 mm/step = 4.0 mm over 40 steps (< 6 mm) and 0 rad rotation progress (< 0.04 rad)
    for n in range(50):
        assert wd.observe(n, np.array([0.0, 0.0, 0.0001 * n]), 0.10, u) is None
    hit = wd.observe(50, np.array([0.0, 0.0, 0.0001 * 50]), 0.10, u)
    assert hit is not None and hit["stall_cause"] == "low_progress_creep"
    assert hit["window_progress_m"] == pytest.approx(0.004, abs=1e-6)

    # Rotational progress >= 0.04 rad over 40 steps prevents false creep stall
    wd_rot = CreepProgressWatchdog()
    for n in range(55):
        assert wd_rot.observe(n, np.zeros(3), max(0.0, 0.20 - 0.0015 * n), u) is None

    # End-to-end servo integration: plant pinned by heavy viscous drag to 0.09 mm/tick (3.6 mm / 40 steps,
    # > 0.8 mm / 22 steps so legacy 22-step stall detector would never fire!)
    rm, cm, q0 = droid_fixture
    plant = WallPlant(rm, q0)
    rb = make_robot(rm, plant)
    motion = make_motion(rm, cm, rb)
    R0, p0 = rb.eef_pose()
    J0 = rm.jacobian(rb.q()[None])[0]
    Jp = np.linalg.pinv(J0[:3])

    def creeping_step(action):
        plant.data.joint_pos[0, :7] += Jp @ np.array([0.0, 0.0, 0.00009])
        return None, None, False, False, {}

    plant.step = creeping_step
    ok, reason, detail = motion._contact(
        {"skill": "move_relative", "profile": "contact"}, R0, p0 + np.array([0.0, 0.0, 0.080]), "drawer"
    )
    assert not ok and reason == "segment_stall"
    assert detail.get("stall_cause") == "low_progress_creep"
    assert 50 <= rb.steps <= 52


def test_coasting_safe_wait_drift_reanchors_prior_momentum_and_still_catches_slide(droid_fixture):
    rm, cm, q0 = droid_fixture
    # 1. Entering wait with unbraked momentum > wait_rest[0] (0.06 rad/s) that decelerates passively over 4 steps:
    # must re-anchor and succeed with wait_elapsed instead of false-triggering wait_drift!
    plant = WallPlant(rm, q0)
    plant.data.joint_vel[0, 0] = 0.45  # residual unbraked momentum from a prior settle_timeout
    rb = make_robot(rm, plant)
    motion = make_motion(rm, cm, rb)
    candidate = dict(skill="wait", gripper="keep", profile="contact", max_steps=15)
    ok, reason, _ = motion._contact(candidate, *rb.eef_pose(), None)
    assert ok and reason == "wait_elapsed" and rb.steps == 15

    # 2. Entering wait with residual velocity AND an unarrested external slide continuing past 6 steps:
    # must still report wait_drift!
    plant2 = WallPlant(rm, q0)
    plant2.data.joint_vel[0, 0] = 0.15
    rb2 = make_robot(rm, plant2)
    motion2 = make_motion(rm, cm, rb2)

    def runaway_slide(action):
        plant2.data.joint_pos[0, 0] += 0.015
        plant2.data.joint_vel[0, 0] = 0.22
        return None, None, False, False, {}

    plant2.step = runaway_slide
    ok2, reason2, info2 = motion2._contact(candidate, *rb2.eef_pose(), None)
    assert not ok2 and reason2 == "wait_drift"
    assert info2["position_error_m"] > 0.015


def test_unplanned_contact_brake_decelerates_even_when_fingertips_touch_surface(droid_fixture):
    rm, cm, q0 = droid_fixture
    plant = WallPlant(rm, q0)
    plant.data.joint_vel[0, 1] = 0.18  # moving > STOP_SPEED (0.05 rad/s) at contact interruption
    rb = make_robot(rm, plant)
    motion = make_motion(rm, cm, rb)
    motion._contact_model = rm
    del motion._contact_clearances
    _, p0 = rb.eef_pose()

    # Place an occupied surface voxel right at the fingertip pads (where a contact move just stopped)
    scene = motion.h.scene = SceneMap(p0 - 0.25, p0 + 0.25, res=0.01)
    scene.state[:] = FREE
    tip_pt = p0 + 0.025 * rb.eef_pose()[0][:, 2]
    scene.add_surface(tip_pt[None])
    scene.finalize()
    from reham.execution.motion import Checker
    ck = Checker(rm, scene)
    motion._contact_checker = lambda: ck

    ex = Executor(rb, rm)
    gate = ex._gate(cm)
    gate.motion = motion
    rb.step_ledger.bind(gate)

    stop_info = ex._stop(cm, guard=None)
    assert stop_info["brake_state"] == "stopped"
    assert stop_info["brake_ticks"] >= 1
    assert stop_info["stop_speed_rad_s"] < 0.05


@pytest.mark.parametrize("com_xy", [(0.18, 0.08), (-0.16, 0.11), (-0.15, -0.12), (0.14, -0.15)])
def test_contact_lift_learns_payload_torque_and_verifies_heavy_end_direction_sign(droid_fixture, com_xy):
    rm, cm, q0 = droid_fixture
    mass = 1.8  # kg -> weight = 17.658 N
    com_offset_world = np.array([com_xy[0], com_xy[1], -0.04], dtype=float)

    class EccentricLiftPlant:
        def __init__(self):
            theta_48mm = float(rm.theta_from_finger(0.5 * 0.048 - rm._pad_offset))
            self.data = SimpleNamespace(
                joint_pos=np.r_[q0, theta_48mm][None].astype(float),
                joint_vel=np.zeros((1, 8), dtype=float),
                applied_torque=np.zeros((1, 8), dtype=float),
            )
            self.z_start = rm.site_pose(rm.full_q(q0[None]))[1][0, 2]

        def step(self, action):
            q = self.data.joint_pos[0, :7].copy()
            v = self.data.joint_vel[0, :7].copy()
            target = np.asarray(action[0, :7].numpy(), dtype=float)
            qf = rm.full_q(q[None])
            J = rm.jacobian(qf)[0]
            _, ps = rm.site_pose(qf)
            # Smoothly transfer weight off table over the first 6 mm of lift
            lift_h = max(0.0, float(ps[0, 2] - self.z_start))
            alpha = min(1.0, lift_h / 0.006) if float(action[0, 7]) > 0.5 else 0.0
            J_com = J[:3] + np.cross(J[3:].T, com_offset_world).T
            M = np.diag(rm._eff_inertia) + (alpha * mass) * (J_com.T @ J_com)
            grav = J_com.T @ np.array([0.0, 0.0, 9.81 * alpha * mass])
            M_inv = np.linalg.inv(M)
            dt_sub = 1.0 / 1200.0
            drive = np.zeros(7)
            for _ in range(80):
                drive = np.clip(400.0 * (target - q) - 80.0 * v, -EFF, EFF)
                v = v + dt_sub * (M_inv @ (drive - grav))
                q = q + dt_sub * v
            self.data.joint_pos[0, :7] = q
            self.data.joint_vel[0, :7] = v
            self.data.applied_torque[0, :7] = drive
            return None, None, False, False, {}

    plant = EccentricLiftPlant()
    rb = make_robot(rm, plant)
    rb.grip_cmd = 1.0
    motion = make_motion(rm, cm, rb)
    motion.gripper_command = "close"
    R0, p0 = rb.eef_pose()

    # Settle unloaded baseline on table for 5 ticks before lifting so _grip_gaps window is primed
    for _ in range(5):
        rb.step(R0, p0, grip=1.0)
    assert np.allclose(rb.payload_torque, 0.0)

    # Execute 35 mm vertical contact probe lift
    ok, reason, detail = motion._contact(
        {"skill": "move_relative", "profile": "contact"}, R0, p0 + np.array([0.0, 0.0, 0.035]), "hammer"
    )
    assert ok and reason == "arrived"

    # 1. Payload torque EMA is already learned BEFORE any transit step!
    J_end = rm.jacobian(rb.q()[None])[0]
    J_com_end = J_end[:3] + np.cross(J_end[3:].T, com_offset_world).T
    true_grav_tau = J_com_end.T @ np.array([0.0, 0.0, 9.81 * mass])
    assert np.linalg.norm(rb.payload_torque) > 0.5 * np.linalg.norm(true_grav_tau)
    assert float(rb.payload_torque @ true_grav_tau) > 0.0

    # 2. Segment detail reports verified positive weight and exact heavy-end unit direction in all 4 quadrants!
    assert detail["estimated_weight_n"] == pytest.approx(9.81 * mass, rel=0.22)
    assert "torque_change_world_nm" in detail and len(detail["torque_change_world_nm"]) == 3
    assert "heavy_end_dir_world" in detail
    heavy_dir = np.asarray(detail["heavy_end_dir_world"], dtype=float)
    true_dir = np.array([com_xy[0], com_xy[1], 0.0])
    true_dir /= np.linalg.norm(true_dir)
    assert float(heavy_dir @ true_dir) > 0.96

    # 3. InertialLoadState populated on motion with exact accel_scale contract
    state = motion._inertial_load_state
    assert isinstance(state, InertialLoadState) and state.attached
    expected_scale = compute_accel_scale(state.estimated_weight_n, state.grip_gap_m, state.thin_hold)
    assert state.accel_scale == pytest.approx(expected_scale, abs=1e-4)
    assert 0.35 <= state.accel_scale < 0.75


def test_accel_scale_and_tipping_threshold_formulas():
    assert compute_heavy_end_direction(np.array([0.20, -0.20, 1.5])) is None  # ||dtau_xy|| = 0.283 < 0.35
    # CoM at (+1, 0, 0) with upward support force (0, 0, +10 N) -> dtau = r x F = (0, -10, 0)
    assert compute_heavy_end_direction(np.array([0.0, -1.0, 0.0])) == (1.0, 0.0, 0.0)
    assert compute_accel_scale(0.0, 0.040, thin_hold=False) == pytest.approx(1.0)
    assert compute_accel_scale(10.0, 0.040, thin_hold=False) == pytest.approx(0.55)
    assert compute_accel_scale(10.0, 0.070, thin_hold=False) == pytest.approx(0.35)
    assert compute_accel_scale(5.0, 0.0018, thin_hold=True) == pytest.approx(1.0 - 0.225 - 0.20)
    state, detail = estimate_lift_load(
        np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 10.0]), np.array([0.0, -0.8, 0.0]),
        gap_m=0.072, thin_hold=False, held=True,
    )
    assert state.attached and state.accel_scale == pytest.approx(0.35)
    assert detail["heavy_end_dir_world"] == [1.0, 0.0, 0.0]
