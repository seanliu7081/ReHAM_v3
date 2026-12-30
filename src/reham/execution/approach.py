"""Decide if an interrupted approach already reached the queued grasp region.

This is a read-only decision at measured rest. A positive decision only permits
the next planned close through the ordinary controller. It grants no further
approach motion, clearance waiver or claim of successful grasp.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from reham.geometry import angle_between
from reham.world.scene import voxel_down
from .finger import encoder_slides
from .observation import _support
from .ownership import _object_name
from .steps import acknowledged_steps, hardware_fault
from .targets import resolve_target
from .trajectory import STOP_SPEED


# Same RGB-D sampling pitch and connectivity as LoadObservation._pad_component.
_PITCH = .004
_LINK = 2 * _PITCH


def _contact_stop(motion, result):
    rb = motion.rb
    if fault := hardware_fault(rb):
        return fault
    brake = result.get("brake") or {}
    if (brake.get("brake_state") != "stopped" or brake.get("hold_reason")
            or not 0 <= brake.get("stop_speed_rad_s", np.inf) < STOP_SPEED
            or np.max(np.abs(rb.joint_vel()[:7])) >= STOP_SPEED):
        return "rest_unconfirmed"
    ticks = brake.get("brake_ticks", -1)
    n = result.get("actions", 0)
    if not 0 <= ticks < n:
        return "no_approach_motion"
    receipts = acknowledged_steps(rb, rb.steps - n)
    if not receipts or any(row.post_status != "ok" or row.phase != ("contact" if i < n - ticks else "brake")
                           for i, row in enumerate(receipts)):
        return "unconfirmed_approach"
    if not np.array_equal(receipts[-1].measured, rb.q()):
        return "stale_receipt"
    # A preview veto can stop the arm short. A postcheck violation, actual
    # overlap or finger obstruction cannot be converted to a local transition.
    if result["reason"] == "obstacle_clearance":
        if result.get("body") not in ("arm", "palm") or not 0 < result.get("clearance_m", 0.) < np.inf:
            return "obstruction"
    if (motion.gripper_command != "open" or not rb.grip_cmd <= 0 or motion.h.held is not None
            or motion.h.checker.attached is not None or motion.gap_floor is not None
            or getattr(motion, "_thin_attached", False) or getattr(motion, "_unresolved_slide", None) is not None
            or getattr(motion, "_f0_failed_gap", None) is not None):
        return "hand_unavailable"
    # The servo stops on a 25 N jump. For a local handoff also reject a
    # persistent load above its 8 N compliant-rest band.
    if getattr(rb, "sensorless", False):
        return "missing_wrist_load"
    force = rb.wrench()[0]
    change = result.get("force_change_world_N", [0., 0., 0.])
    if not (np.linalg.norm(force) < 25. and np.linalg.norm(change) < 8.):
        return "wrist_load"


def _surface(motion, R, p, opening, anchor, sweep):
    """Require one connected depth patch in the closing volume, excluding supports."""
    geom = motion.h.gripper_geom
    points = voxel_down(np.concatenate([f.backproject(~f.robot_mask, 2)[0] for f in motion.frames]), _PITCH)
    if not len(points):
        return None, "no_depth"
    above = _support(motion.h, points) > .006
    plane = motion._support_planes(points, above, p)
    xyz = (points - p) @ R
    x, y, z = xyz.T
    lo, hi = geom["pad_z"]
    swept = ((np.abs(x) <= opening / 2 + _PITCH) & (np.abs(y) <= geom["pad_y"] + _PITCH / 2)
             & (z >= lo + sweep.tip_z_bounds_m[0] - hi) & (z <= sweep.tip_z_bounds_m[1]))
    if np.any(swept & plane):
        return None, "support_in_sweep"
    # Connect across the visible top of a part even if the two side faces
    # are separated in the pad slab. Limit the graph to the hand's vicinity.
    near = above & ~plane & (np.linalg.norm(xyz, axis=1) <= opening)
    if not (swept & near).any():
        return None, "empty_capture_region"
    tree = cKDTree(points[near])
    graph = tree.sparse_distance_matrix(tree, _LINK, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    seen = np.unique(labels[swept[near]])
    if len(seen) != 1:
        return None, "ambiguous_material"
    if anchor is not None:
        distance, index = tree.query(anchor)
        if distance > _LINK or labels[index] != seen[0]:
            return None, "anchor_unobserved"
    return xyz[swept & near], None


def assess_approach(session, segment, action, result, successor):
    """Use calibrated aperture, pad area and live depth at the braked pose."""
    h, motion = session.h, session.motion
    rb = h.rb
    evidence = dict(step=rb.steps)

    def decline(reason):
        return dict(evidence, allow=False, reason=reason)

    if (result.get("ok") is not False or result.get("reason") not in
            ("segment_stall", "contact_timeout", "obstacle_clearance")
            or action.get("profile") != "contact" or action.get("skill") not in
            ("move_to_pose", "approach", "move_relative") or segment.get("checkpoint") != "none"
            or result.get("require_reobserve") or action.get("_anchor_unavailable_reason")):
        return decline("ineligible_approach")
    choices = (successor or {}).get("candidates", ())
    if not choices or any(c.get("skill") != "set_gripper" or c.get("gripper") != "close" for c in choices):
        return decline("no_queued_close")
    name = _object_name(segment.get("object"))
    if not name or name != _object_name(successor.get("object")):
        return decline("target_mismatch")
    if why := _contact_stop(motion, result):
        return decline(why)
    q = rb.q()
    if not motion.frames or any(f.step != rb.steps or not np.array_equal(f.q, q) for f in motion.frames):
        return decline("stale_observation")
    entry_R = np.asarray(result.get("entry_rotation"), float)
    entry_p = np.asarray(result.get("entry_xyz_m"), float)
    if entry_R.shape != (3, 3) or entry_p.shape != (3,) or not np.isfinite(entry_R).all() or not np.isfinite(entry_p).all():
        return decline("missing_entry")
    goal_R, goal, _, _ = resolve_target(motion, action, entry_R, entry_p)
    if not np.isfinite(goal).all() or not np.allclose(goal, result.get("target_xyz_m", np.nan), atol=.0001, rtol=0):
        return decline("unresolved_target")
    anchor = None
    if key := action.get("anchor_id"):
        record = session.protocol.active_anchors.get(key)
        if (not record or record.get("read_only")
                or record.get("target_object") and _object_name(record["target_object"]) != name
                or not np.allclose(record["xyz_m"], goal - action["offset_xyz_m"], atol=1e-7, rtol=0)):
            return decline("stale_anchor")
        anchor = record["xyz_m"]

    R, p = rb.eef_pose()
    if not (np.isfinite(R).all() and np.isfinite(p).all() and np.isfinite(getattr(h, "visual_table_z", np.nan))):
        return decline("invalid_pose_or_support")
    opening = rb.measured_opening(q, conservative=True)
    geom = h.gripper_geom
    full = 2 * geom["pad_inner_open"]
    if not full - _PITCH <= opening <= full + _PITCH:
        return decline("partial_open")
    # Bound pad displacement from orientation error at the farthest jaw corner.
    radius = np.linalg.norm([opening / 2, geom["pad_y"], max(map(abs, geom["pad_z"]))])
    reserve = _PITCH / 2 + 2 * radius * np.sin(angle_between(goal_R, R) / 2)
    delta = np.abs((goal - p) @ R)
    margins = np.array([opening / 2, geom["pad_y"], np.ptp(geom["pad_z"]) / 2]) - delta - reserve
    evidence.update(residual_m=delta.tolist(), pad_margin_m=margins.tolist())
    if not np.all(margins > 0):
        return decline("outside_pad_margin")
    sweep = motion.gripper_sweep(full, 0.)
    furthest = geom["tip_z"] + sweep.max_advance_m
    extents = [geom["finger_x_open_tip"], geom["finger_y"]]
    bottom = p[2] - np.abs(R[2, :2]) @ extents + min(R[2, 2] * furthest, R[2, 2] * geom["finger_root_z"])
    if bottom <= h.visual_table_z:
        return decline("support_in_sweep")
    if result["reason"] == "obstacle_clearance":
        # Recheck the measured arm and palm against the refreshed scene.
        rows = motion._contact_clearances(motion._contact_checker(), (), q[:7], encoder_slides(q))
        if any(not row[0] > 0. for row in rows.values()):
            return decline("measured_obstruction")
    patch, why = _surface(motion, R, p, opening, anchor, sweep)
    if why:
        return decline(why)
    width = float(np.ptp(patch[:, 0]))
    evidence.update(visible_width_m=width, samples=len(patch))
    margins[0] = min(margins[0] - width / 2, opening / 2 - np.abs(patch[:, 0]).max() - reserve)
    evidence["pad_margin_m"] = margins.tolist()
    if margins[0] <= 0:
        return decline("insufficient_aperture")

    # Check where the pads will be when reaching the observed width. A
    # linkage can advance the pads along Z as the jaws close.
    advance = motion.gripper_sweep(full, width).axial_delta_m
    lo, hi = np.asarray(geom["pad_z"]) + advance
    x, y, z = patch.T
    capture = x[(np.abs(y) <= geom["pad_y"]) & (z >= lo) & (z <= hi)]
    if min(np.count_nonzero(capture < -_PITCH), np.count_nonzero(capture > _PITCH)) < 2:
        return decline("insufficient_opposing_depth")
    return dict(evidence, allow=True, reason="within_capture_region")
