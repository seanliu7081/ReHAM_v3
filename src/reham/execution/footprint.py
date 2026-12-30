"""Horizontal fit of a measured, rigidly carried surface in a requested destination."""
from __future__ import annotations

import numpy as np

from .ownership import _object_name


def fit_footprint(points_site, rotation, half_xy, uncertainty, *, offset_xy=(0., 0.)):
    """Compute feasible grip-site XY offsets with Z and orientation fixed.

    Each observed point plus its uncertainty must lie inside the destination.
    Keep a valid nominal offset exactly. When correction is needed on one axis,
    center only that axis to recover the maximum remaining tracking margin.
    """
    cloud, rotation = np.asarray(points_site, float), np.asarray(rotation, float)
    half, offset = np.asarray(half_xy, float), np.asarray(offset_xy, float)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 3 or not np.isfinite(cloud).all()
            or rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-6)
            or np.linalg.det(rotation) <= 0. or half.shape != (2,) or offset.shape != (2,)
            or not np.isfinite(half).all() or not np.all(half > 0.)
            or not np.isfinite(offset).all() or not 0. <= uncertainty < np.inf):
        return dict(status="unobserved")
    surface = (cloud @ rotation.T)[:, :2]
    lower = -half + uncertainty - surface.min(axis=0)
    upper = half - uncertainty - surface.max(axis=0)
    # At exact fit, cancellation and rotations can invert an interval by a
    # few floating-point units. Keep the full physical uncertainty above.
    roundoff = 8 * np.finfo(float).eps
    touching = np.abs(upper - lower) <= roundoff
    lower[touching] = upper[touching] = (lower[touching] + upper[touching]) / 2
    margin = np.minimum(offset - lower, upper - offset)
    margin[np.abs(margin) <= roundoff] = 0.
    result = dict(lower_m=lower.tolist(), upper_m=upper.tolist(), margin_m=margin.tolist(),
                  samples=len(cloud), uncertainty_m=float(uncertainty))
    if np.any(lower > upper):
        return dict(result, status="infeasible")
    selected = np.where(margin >= 0., offset, (lower + upper) / 2.)
    return dict(result, status="fits" if np.all(margin >= 0.) else "adjust",
                correction_m=(selected - offset).tolist())


def measured_fit(motion, name, rotation, half_xy, *, offset_xy=(0., 0.)):
    h = motion.h
    obj, att = h.objects.get(h.held), h.checker.attached
    gap = motion.rb.finger_opening()
    if (motion.gripper_command != "close" or not obj or att is None or att.oid != h.held
            or not _object_name(name) or _object_name(obj.name) != _object_name(name)
            or not np.isfinite(gap) or motion._at_stop(gap) or not motion.holds_object()):
        return dict(status="unobserved")
    return fit_footprint(att.pts_site, rotation, half_xy, motion.trace_ladder["perception"], offset_xy=offset_xy)


class Destination:
    """Use a local placement region only if explicitly supplied for this transfer."""

    def __init__(self):
        self.region = None

    def prepare(self, motion, segment):
        action = segment["candidates"][0]
        fit = action.get("fit_half_m")
        if fit is None and (self.region is None or action["gripper"] != "open"):
            return segment, None
        if action.get("_anchor_unavailable_reason"):
            return segment, None  # standard anchor rejection
        name = segment["object"]
        motion._refresh()
        if fit is not None:
            target = np.asarray(action["xyz_m"])
            center = target[:2]
            rotation = (motion.bridge.site_rotation(action["quaternion_wxyz"]) if action.get("quaternion_wxyz")
                        else motion.rb.eef_pose()[0])
            if motion.gripper_command == "close" and motion.h.held is None:
                motion._attach(name)
            evidence = measured_fit(motion, name, rotation, fit)
            if evidence["status"] in ("fits", "adjust"):
                self.region = (center, fit, motion.h.held)
            phase = "carry"
        else:
            center, fit, owner = self.region
            rotation, position = motion.rb.eef_pose()
            evidence = (measured_fit(motion, name, rotation, fit, offset_xy=position[:2] - center)
                        if motion.h.held == owner else dict(status="unobserved"))
            phase = "open"
        status = evidence["status"]
        motion.h.log("v2_footprint", queue=motion.rb.step_queue, segment_id=segment["id"], object=name,
                     phase=phase, center_xy_m=center.tolist(), half_xy_m=fit, **evidence)
        if status == "fits":
            if phase == "open":
                self.region = None
            return segment, None
        if phase == "carry" and status == "adjust":
            position = target + np.r_[evidence["correction_m"], 0.]
            corrected = dict(action, xyz_m=position.tolist(), _region_xyz_m=target.tolist())
            return dict(segment, candidates=[corrected]), None
        return segment, dict(ok=False, actions=0, candidate=0, reason="placement_fit_unconfirmed",
                             fit=evidence, require_reobserve=True)
