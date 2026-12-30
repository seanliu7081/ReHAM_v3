"""Segment policy independent of camera layout, host clock and actuator representation."""

import numpy as np

from reham.geometry import rot_err
from .motion import load_identity
from .steps import hardware_fault
from .targets import measured_entry, resolve_target, relay_accepts


def _move(motion, group, segment, successor):
    rb = motion.rb
    goals = [(i, R, p) for i, c, R, p in group]
    # A fitted carry is followed by relative descent or opening. Neither
    # operation would make up for a planned axial standoff.
    options = {"allow_standoff": False} if group[0][1].get("fit_half_m") else {}
    checkpoint = segment.get("checkpoint", "none") != "none"
    if checkpoint or successor is None:
        ok, why, detail = motion._transit(goals, segment["object"], **options)
    else:
        ok, why, detail = motion._transit(goals, segment["object"], next_segment=successor, **options)
        if ok and "next_entry" not in detail:
            detail["next_entry"] = measured_entry(motion, successor, *rb.eef_pose())
    if ok and checkpoint:
        motion._standoff_relay = None
        detail["next_entry"] = measured_entry(motion, None, *rb.eef_pose(), checkpoint=True)
    return ok, why, detail


def retry_entry(motion):
    """Snapshot the physical entry shared by adjacent candidates of one segment."""
    rb = motion.rb
    checker = getattr(motion.h, "checker", None)
    ledger = getattr(rb, "step_ledger", None)
    measurements = tuple(np.array(read(), dtype=float, copy=True)
                         for name in ("q", "joint_vel", "finger_opening")
                         if callable(read := getattr(rb, name, None)))
    generation = (rb.steps, len(getattr(ledger, "receipts", ())),
                  getattr(motion, "box_revision", None), getattr(motion.h, "held", None),
                  load_identity(getattr(checker, "attached", None)))
    return generation, measurements


def retry_valid(motion, entry, reason, detail):
    rb = motion.rb
    if rb.steps != entry[0][0] or hardware_fault(rb):
        return False
    if reason in ("step_budget", "timeout", "stale_step_prediction") or detail.get("require_reobserve"):
        return False
    generation, now = retry_entry(motion)
    if (generation != entry[0] or len(now) != len(entry[1])
            or any(not np.isfinite(b).all() or not np.array_equal(a, b) for a, b in zip(entry[1], now))):
        detail.update(require_reobserve=True, retry_invalidated="entry_changed")
        return False
    return True


def outside_envelope(R0, p0, goal):
    R, p, limits, _ = goal
    return dict(reason="target_exceeds_profile_envelope", distance_m=float(np.linalg.norm(p - p0)),
                span_m=limits[0], rotation_rad=float(np.linalg.norm(rot_err(R, R0))), max_rotation_rad=limits[1])


def execute_group(motion, segment, *, next_segment=None):
    """Submit one contact or a set of adjacent transit endpoints. No local retries.

    Candidates carry their wire index from here on. The receipts and the result
    report rb.step_candidate_index: the only valid candidate, the endpoint TRACE
    executed, or None when nothing was selected.
    """
    rb = motion.rb
    relay, motion._standoff_relay = getattr(motion, "_standoff_relay", None), None
    if relay is not None and not relay.valid_for(motion):
        relay = None
    R0, p0 = rb.eef_pose()
    valid, rejected = [], []
    for index, candidate in zip(segment["_candidate_indices"], segment["candidates"]):
        goal = segment.get("_contact_goal") or resolve_target(motion, candidate, R0, p0)
        R, p, limits, accepted = goal
        if relay is not None:
            permitted = relay_accepts(motion, relay, candidate, R0, p0, R, p, limits, index)
            if hasattr(motion.h, "log"):
                motion.h.log("v9_f3_relay", relayed=[index] if permitted and not accepted else [],
                             **relay.describe(p0), carried_segments=relay.carried)
            accepted |= permitted
        if accepted:
            valid.append((index, candidate, R, p))
        else:
            rejected.append(dict(candidate=index, **outside_envelope(R0, p0, goal)))
    if not valid:
        return dict(ok=False, reason="target_exceeds_profile_envelope", candidate=None, rejections=rejected)
    index, candidate, R, p = valid[0]
    profile, skill = candidate["profile"], candidate["skill"]
    rb.step_phase = "gripper" if skill == "set_gripper" else profile
    rb.step_candidate_index = index if len(valid) == 1 else None
    motion._active_goal_freedoms = {
        idx: cand.get("orientation_freedom")
        for idx, cand, _, _ in valid
        if cand.get("orientation_freedom") is not None
    }
    motion._active_appearance_query = segment.get("appearance_query")
    try:
        if profile == "transit":
            ok, why, detail = _move(motion, valid, segment, next_segment)
        else:
            ok, why, detail = motion._contact(candidate, R, p, segment["object"])
            diagnostic = getattr(motion, "_f2_segment", None)
            if diagnostic is not None and hasattr(motion.h, "log"):
                motion.h.log("v9_f2_contact", skill=skill, candidate=index,
                             ok=ok, reason=why, **diagnostic.summary())
    except getattr(motion, "interrupts", ()):
        motion._episode_end_cut(rb.step_candidate_index if rb.step_candidate_index is not None else index,
                                None if profile == "transit" else candidate)
        raise
    finally:
        motion._active_goal_freedoms = {}
        motion._active_appearance_query = None
    result = dict(detail, ok=ok, reason=why)
    for other, evidence in result.pop("end_rejections", {}).items():
        rejected.append(dict(candidate=other, **evidence))
    if rejected:
        result["rejections"] = sorted(rejected, key=lambda item: item["candidate"])
    winner = result["candidate"] = rb.step_candidate_index
    if winner is not None and skill not in ("wait", "set_gripper"):
        target = next((pos for idx, _, _, pos in valid if idx == winner), None)
        if target is not None:
            result.setdefault("target_xyz_m", np.round(target, 4).tolist())
    if relay is not None and ok and segment.get("checkpoint", "none") == "none" and skill in ("wait", "set_gripper"):
        motion._carry_relay(relay, segment)
    return result
