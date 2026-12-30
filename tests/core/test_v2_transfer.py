"""Physical witnesses use calibrated views and measured feedback, without a simulator."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.observation import LoadObservation
from reham.execution.review import ReviewMotion
from reham.execution.transfer import assess_lift, assess_release
from reham.perception.frames import Frame


class Motion(LoadObservation, ReviewMotion):
    gap_tolerance_m = .0008
    thin_lift_m = .012

    @staticmethod
    def _at_stop(gap):
        return gap <= .002


def rig(*, release=False):
    m = Motion()
    gap = .080 if release else .036
    rot = np.diag([1., -1., -1.])
    p = np.array([0., 0., .120])
    rb = m.rb = NS(steps=24, gap=gap, eef_pose=lambda: (rot, p),
                   finger_opening=lambda: rb.gap, q=lambda: np.r_[p, np.zeros(4), gap/2, -gap/2],
                   measured_opening=lambda q, conservative: rb.gap)
    m.grasp_name, m.close_step = "sample", 5
    m.gripper_command = "open" if release else "close"
    m.gaps, m.gap_floor = [gap] * 5, gap
    m.h = NS(rb=rb, held=None, checker=NS(attached=None), objects={}, rm=NS(),
             gripper_geom={"pad_z": (-.016, .012), "pad_y": .012, "pad_inner_open": .04},
             visual_table_z=0., scene=NS(plane_distance=lambda points: points[:, 2]))
    # One top-down pinhole camera. The raised face has a measurable slope
    # so a tabletop or flat bin bottom alone cannot pass the release check.
    size = 128
    T = np.eye(4)
    T[:3, :3], T[2, 3] = rot, .45
    K = np.array([[240., 0., 64.], [0., 240., 64.], [0., 0., 1.]])
    depth = np.full((size, size), .45)
    center = .045 if release else .120
    u = (np.arange(size) + .5 - 64.) / 240.
    face = (.45 - center) / (1. + .5*u)
    patch = (np.abs(face*u)[None, :] < .018) & (np.abs(face[None, :]*u[:, None]) < .020)
    depth[patch] = np.broadcast_to(face, depth.shape)[patch]
    f = Frame("external", np.zeros((*depth.shape, 3), np.uint8), depth, K, T, np.zeros_like(depth, bool),
              rb.steps, rb.q())
    m.frames = (f,)
    mark = dict(step=12, object="sample", gap_m=gap, xyz_m=[0., 0., .055], quaternion_wxyz=[0., 1., 0., 0.])
    if release:
        mark.update(before_gap_m=.036, held_xyz_m=f.backproject(patch, 2)[0] + np.array([0., 0., .008]))
    return NS(h=m.h, motion=m), mark


@pytest.mark.parametrize("bound", [False, True])
def test_lift_observes_surface_without_binding_or_motion(bound):
    session, close = rig()
    h, m = session.h, session.motion
    if bound:
        R, p = h.rb.eef_pose()
        live = m._pad_component(R, p, h.rb.gap)
        h.held, h.objects[7] = 7, NS(name="sample")
        h.checker.attached = NS(oid=7, pts_site=(live - p) @ R)
    attached = h.checker.attached
    report = assess_lift(session, "sample", close)
    assert report["allow"] and report["requires_attachment"] is not bound
    assert report["observed_clearance_m"] > .1 and report["pad_voxels"] >= 5
    assert h.checker.attached is attached and h.rb.steps == 24
    json.dumps(report, allow_nan=False)
    if bound:
        attached.pts_site += .08
        assert assess_lift(session, "sample", close)["reason"] == "payload_disagreement"


@pytest.mark.parametrize("fault", [
    "stale", "occluded", "thin", "gap_drift", "gap_rise", "wrong_name", "no_lift",
    "near_table", "lost", "unsupported", "stale_close", "unresolved", "edge", "one_sided",
])
def test_lift_ambiguity_keeps_review(fault):
    session, mark = rig()
    m, h = session.motion, session.h
    fr = m.frames[0]
    if fault == "stale":
        fr.step -= 1
    elif fault == "stale_close":
        m.close_step = mark["step"] + 1
    elif fault == "occluded":
        fr.robot_mask[:] = True
    elif fault == "thin":
        m._thin_attached = True
    elif fault == "gap_drift":
        m.gaps[1] -= .005
    elif fault == "gap_rise":
        mark["gap_m"] -= .010
    elif fault == "wrong_name":
        mark["object"] = "other"
    elif fault == "no_lift":
        mark["xyz_m"][2] = .118
    elif fault == "near_table":
        h.visual_table_z = .110
    elif fault == "lost":
        m.gap_floor = None
    elif fault == "unsupported":
        h.visual_table_z = np.nan
    elif fault == "unresolved":
        h.rb.step_ledger = NS(pending=object())
    elif fault == "edge":
        fr.meta["edge_mask"] = np.ones_like(fr.robot_mask)
    elif fault == "one_sided":
        fr.robot_mask[:, :64] = True
    result = assess_lift(session, "sample", mark)
    assert not result["allow"]
    json.dumps(result, allow_nan=False)


def test_release_requires_observed_separation_after_retreat():
    session, opened = rig(release=True)
    result = assess_release(session, "sample", opened)
    assert result["allow"] and result["reason"] == "separation_observed"
    assert result["matched_voxels"] >= 8 and "success" not in result
    assert session.h.rb.steps == 24
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault", [
    "no_reference", "no_retreat", "occluded", "thin", "partly_open", "still_bound",
    "between_pads", "away", "floor_only", "stale", "no_depth", "wrong_name",
])
def test_release_ambiguity_keeps_review(fault):
    session, opened = rig(release=True)
    m, h = session.motion, session.h
    fr = m.frames[0]
    if fault == "no_reference":
        del opened["held_xyz_m"]
    elif fault == "no_retreat":
        opened["xyz_m"][2] = .119
    elif fault == "occluded":
        fr.robot_mask[54:74, 45:83] = True
    elif fault == "thin":
        opened["before_gap_m"] = .001
    elif fault == "partly_open":
        h.rb.gap = .054
    elif fault == "still_bound":
        h.held = 12
    elif fault == "between_pads":
        fr.depth[58:70, 56:72] = .33
    elif fault == "away":
        opened["held_xyz_m"][:, 1] += .08
    elif fault == "floor_only":
        fr.depth[:] = .405
    elif fault == "stale":
        fr.q[0] += .01
    elif fault == "no_depth":
        fr.depth[:] = np.inf
    elif fault == "wrong_name":
        opened["object"] = "other"
    result = assess_release(session, "sample", opened)
    assert not result["allow"]
    json.dumps(result, allow_nan=False)


def test_release_flat_block_top_with_visible_edges_and_occluded_second_view():
    session, opened = rig(release=True)
    fr = session.motion.frames[0]
    patch = fr.depth != .45
    fr.depth[patch] = .405
    opened["held_xyz_m"] = fr.backproject(patch, 2)[0]
    hidden = Frame("wrist", fr.rgb, fr.depth, fr.K, fr.T_wc, np.ones_like(fr.robot_mask), fr.step, fr.q)
    session.motion.frames = (fr, hidden)
    assert assess_release(session, "sample", opened)["allow"]
    fr.depth[:] = .405
    assert not assess_release(session, "sample", opened)["allow"]


def test_lift_rejects_unchanged_full_opening():
    session, close = rig()
    session.h.rb.gap = close["gap_m"] = .08
    session.motion.gaps[:] = [.08] * 5
    assert assess_lift(session, "sample", close)["reason"] == "ambiguous_grip"


def test_release_finishes_opening_during_withdrawal():
    session, opened = rig(release=True)
    opened["gap_m"] = .07395
    session.h.rb.gap = .0788
    assert assess_release(session, "sample", opened)["allow"]
    opened["gap_m"] = opened["before_gap_m"]
    assert assess_release(session, "sample", opened)["reason"] == "insufficient_opening"
