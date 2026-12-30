"""Read-only witnesses for physical checkpoints in an already authorized transfer.

Failure to establish a witness leaves the normal visual handoff in place. These
checks cannot establish semantic identity, seating or final task completion.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from reham.world.scene import depth_disproves_points, voxel_down
from .observation import HELD_MAX_RADIUS, _support
from .ownership import _object_name
from .review import REVIEW
from .steps import hardware_fault

# The shared pad-component extractor downsamples measured surfaces at this pitch.
_PITCH = .004
_MIN_PATCH = 8


def _unknown(reason, **evidence):
    return dict(allow=False, reason=reason, **evidence)


def _unavailable(session, name, mark, command):
    """Check provenance against the measured robot at this exposure."""
    m, rb = session.motion, session.h.rb
    if not mark or not _object_name(name) or _object_name(mark.get("object")) != _object_name(name):
        return "ambiguous_object"
    if fault := hardware_fault(rb):
        return fault
    if m.gripper_command != command or not 0 <= mark["step"] < rb.steps:
        return "unconfirmed_motion"
    q = rb.q()
    if not m.frames or any(f.step != rb.steps or f.q is None or not np.allclose(f.q, q, rtol=0, atol=1e-7)
                           for f in m.frames):
        return "stale_exposure"
    if not np.isfinite([mark["gap_m"], *mark["xyz_m"], rb.finger_opening()]).all():
        return "invalid_measurement"
    if not np.isfinite(getattr(session.h, "visual_table_z", np.nan)):
        return "unknown_support"


def _pads(h, gap):
    geom = h.gripper_geom
    z = np.asarray(geom["pad_z"], float)
    sweep = getattr(h.rm, "gripper_sweep", None)
    if sweep:
        z = z + sweep(2 * geom["pad_inner_open"], gap).axial_delta_m
    return z, geom["pad_y"]


def assess_lift(session, object_name: str, close: dict) -> dict:
    """Look for a raised, gripped surface. Never create an attachment here."""
    if error := _unavailable(session, object_name, close, "close"):
        return _unknown(error)
    m, h = session.motion, session.h
    rb = h.rb
    if _object_name(m.grasp_name) != _object_name(object_name) or m.close_step is None or m.close_step > close["step"]:
        return _unknown("grasp_changed")
    R, p = rb.eef_pose()
    gap, gaps = float(rb.finger_opening()), np.asarray(m.gaps, float)
    rise = float(p[2] - close["xyz_m"][2])
    if not np.isfinite(p).all() or not np.isfinite(R).all():
        return _unknown("invalid_pose")
    if rise < m.thin_lift_m:
        return _unknown("lift_unobserved", rise_m=rise)
    if (m._at_stop(gap) or min(gap, close["gap_m"]) <= REVIEW.closed_empty_gap_m
            or getattr(m, "_thin_attached", False) or m.gap_floor is None
            or gap >= 2 * h.gripper_geom["pad_inner_open"] - m.gap_tolerance_m):
        return _unknown("ambiguous_grip")
    # Use samples the servo collected while lifting. Never wait for extra samples.
    if (len(gaps) < 5 or not np.isfinite(gaps).all() or np.ptp(gaps) > m.gap_tolerance_m
            or abs(gap - gaps[-1]) > m.gap_tolerance_m or abs(gap - close["gap_m"]) > _PITCH):
        return _unknown("changing_grip")
    live = m._pad_component(R, p, gap)
    if len(live) < _MIN_PATCH or not np.isfinite(live).all():
        return _unknown("insufficient_pad_surface")
    local = (live - p) @ R
    z, y = _pads(h, gap)
    at_pad = ((np.abs(local[:, 0]) <= gap / 2 + _PITCH) &
              (np.abs(local[:, 1]) <= y + _PITCH) &
              (local[:, 2] >= z[0] - _PITCH) & (local[:, 2] <= z[1] + _PITCH))
    patch = local[at_pad, 0]
    if (len(patch) < REVIEW.slab_min_points or np.count_nonzero(patch <= -gap / 4) < 2
            or np.count_nonzero(patch >= gap / 4) < 2):
        return _unknown("weak_pad_overlap", pad_voxels=int(at_pad.sum()))

    # The model, when present, must agree with the fresh pad component. When
    # absent the next transit still has to attach, plan and certify the load.
    att = h.checker.attached
    lowest = float(_support(h, live).min())
    if att is not None or h.held is not None:
        held = h.objects.get(h.held)
        if (att is None or held is None or att.oid != h.held or
                _object_name(held.name) != _object_name(object_name)):
            return _unknown("payload_changed")
        expected = att.pts_site
        if not len(expected) or not np.isfinite(expected).all():
            return _unknown("invalid_payload")
        dist = cKDTree(expected).query(local[at_pad])[0]
        if np.median(dist) > REVIEW.cluster_link_m:
            return _unknown("payload_disagreement")
        lowest = min(lowest, float(_support(h, p + expected @ R.T).min()))
    if lowest <= REVIEW.cluster_link_m:
        return _unknown("support_near_payload", observed_clearance_m=lowest)
    return dict(allow=True, reason="lift_observed", requires_attachment=att is None,
                gap_m=gap, rise_m=rise, observed_clearance_m=lowest, pad_voxels=int(at_pad.sum()),
                observed_bounds_site_m=np.stack((local.min(0), local.max(0))).round(5).tolist())


def _visible_air(m, points):
    """Require actual unobstructed rays. Missing returns cannot verify separation."""
    through = np.zeros(len(points), bool)
    for fr in m.frames:
        invalid = fr.robot_mask | ~np.isfinite(fr.depth) | (fr.depth >= 5.)
        through |= depth_disproves_points(fr, points, _PITCH, occlusion_mask=invalid)
    return through


def _clear_aperture(m, R, p, gap):
    z, y = _pads(m.h, gap)
    points = np.array([[x, b, z.mean()] for x in (-gap / 4, 0., gap / 4) for b in (-y / 2, 0., y / 2)])
    through = _visible_air(m, p + points @ R.T)
    return bool(through.reshape(3, 3).any(axis=1).all())


def _distinct_patch(m, match, expected, radius):
    # A return on just one edge of a nearby wall is insufficient.
    if np.any(np.ptp(match[:, :2], axis=0) < np.ptp(expected[:, :2], axis=0) / 3):
        return False
    lo, hi = np.quantile(match[:, 2], [.1, .9])
    if hi - lo >= radius:
        return True
    # A single flat top can still be visible on a block. Probe beyond the
    # predicted silhouette to distinguish its edges from a broad bin floor.
    width = np.ptp(expected[:, :2], axis=0)
    offset = np.eye(2, 3) * (.5 * width + 2 * radius)[:, None]
    center = (expected.min(0) + expected.max(0)) / 2
    center[2] = (hi + lo) / 2
    return np.count_nonzero(_visible_air(m, center + np.vstack((offset, -offset)))) >= 3


def _landing(m, expected):
    """Seek a visible patch near the last carried surface, allowing downward settling.

    Compare to the pre-open surface under a bounded vertical translation.
    A flat bin floor alone cannot supply a witness.
    """
    live = np.concatenate([f.backproject(~f.robot_mask, 2)[0] for f in m.frames])
    if not len(live):
        return None
    descent = .5 * float(np.ptp(expected[:, 2]))
    radius = 2 * _PITCH
    lo = expected.min(0) - radius - np.array([0., 0., descent])
    hi = expected.max(0) + radius
    live = voxel_down(live[np.all((lo <= live) & (live <= hi), axis=1)], _PITCH)
    live = live[_support(m.h, live) > REVIEW.slab_margin_m]
    if len(live) < _MIN_PATCH:
        return None
    tree = cKDTree(live)
    best = None
    for dz in np.arange(0., descent + _PITCH, radius):
        distance, idx = tree.query(expected - [0., 0., dz], distance_upper_bound=radius)
        match = live[np.unique(idx[np.isfinite(distance)])]
        if len(match) < _MIN_PATCH or np.isfinite(distance).mean() < .20:
            continue
        if best is None or len(match) > len(best[0]):
            best = match, float(dz)
    if best is not None and _distinct_patch(m, best[0], expected, radius):
        return dict(matched_voxels=len(best[0]), estimated_descent_m=best[1])


def assess_release(session, object_name: str, opened: dict) -> dict:
    """Confirm opening and spatial separation after retreat, without asserting stable placement."""
    if error := _unavailable(session, object_name, opened, "open"):
        return _unknown(error)
    m, h = session.motion, session.h
    rb = h.rb
    if h.held is not None or h.checker.attached is not None:
        return _unknown("payload_still_bound")
    gap = float(rb.measured_opening(rb.q(), conservative=True))
    before = opened.get("before_gap_m")
    # The open acknowledgement can arrive while the fingers are still moving.
    # Require an actual increase there, and the full conservative clearance now.
    if (before is None or not np.isfinite([before, gap]).all() or before <= REVIEW.closed_empty_gap_m
            or opened["gap_m"] <= before + m.gap_tolerance_m
            or gap < max(REVIEW.retract_open_min_m, before + m.gap_tolerance_m)):
        return _unknown("insufficient_opening")
    expected = np.asarray(opened.get("held_xyz_m"), float)
    if (expected.ndim != 2 or expected.shape[1] != 3 or len(expected) < _MIN_PATCH
            or not np.isfinite(expected).all() or np.ptp(expected, axis=0).max() > 2 * HELD_MAX_RADIUS):
        return _unknown("no_release_reference")
    R, p = rb.eef_pose()
    if not np.isfinite(p).all() or not np.isfinite(R).all():
        return _unknown("invalid_pose")
    retreat = float(np.linalg.norm(p - opened["xyz_m"]))
    if retreat < REVIEW.cluster_link_m:
        return _unknown("retreat_unobserved")
    if len(m._pad_slab_points(R, p, gap)) >= REVIEW.slab_min_points:
        return _unknown("material_between_pads")
    if not _clear_aperture(m, R, p, gap):
        return _unknown("aperture_occluded")
    match = _landing(m, expected)
    if not match:
        return _unknown("landing_unobserved")
    return dict(allow=True, reason="separation_observed", retreat_m=retreat, gap_m=gap, **match)
