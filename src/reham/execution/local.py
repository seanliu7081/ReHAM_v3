"""Selective local control at existing queue boundaries, independent of the simulator."""
from __future__ import annotations

from time import monotonic

import numpy as np

from .ownership import _object_name
from .steps import acknowledged_steps
from .targets import measured_entry
from .trajectory import STOP_SPEED


def _matches(left, right):
    return bool(left and right and _object_name(left) == _object_name(right))


def _refuse(reason, **details):
    return dict(allow=False, reason=reason, **details)


def _sample(segment, rb, pose, gap):
    return dict(object=segment["object"], step=rb.steps, xyz_m=list(pose[:3]),
                quaternion_wxyz=list(pose[3:7]), gap_m=float(gap))


class LocalController:
    """One episode's measured grasp history and bounded decisions. Never sends actuator commands."""

    def __init__(self, session):
        self.session = session
        self.mode = getattr(getattr(session, "policy", None), "local_control", "off")
        self.close = self.opened = self._exposure = None

    def take_exposure(self):
        """Reuse the last locally observed frame only for the exact same stationary simulator tick."""
        cached, self._exposure = self._exposure, None
        rb = self.session.h.rb
        if cached and cached[0].step == rb.steps and np.array_equal(next(iter(cached[0].values())).q, rb.q()):
            return cached

    def _refresh(self):
        s = self.session
        if s.budget.stop():
            return False
        frames = s.capture()
        stamp = monotonic()
        if frames.step != s.h.rb.steps or not np.array_equal(next(iter(frames.values())).q, s.h.rb.q()):
            return False
        s.observe(frames)
        self._exposure = (frames, stamp)
        return not s.budget.stop()

    def _emit(self, segment, kind, evidence, *, action="continue"):
        rb = self.session.h.rb
        decision = action if evidence["allow"] else "review"
        self.session.h.log("v2_decision", queue=rb.step_queue, segment_id=segment["id"],
                           object=segment["object"], kind=kind, decision=decision,
                           reason=evidence["reason"], mode=self.mode, evidence=evidence)
        return decision if self.mode == "active" else "review"

    def before(self, segment):
        """Capture the world model before a successful open would clear its ownership."""
        if self.mode == "off":
            return None
        motion = self.session.motion
        if segment["candidates"][0]["gripper"] == "open" and self.session.h.held is not None:
            points = motion._payload_world()
            if points is not None:
                return dict(held_xyz_m=np.array(points, copy=True),
                            before_gap_m=float(self.session.h.rb.finger_opening()))

    def record(self, segment, action, result, pose, gap, before):
        if self.mode == "off":
            return
        if not result["ok"]:
            self.close = self.opened = None
            return
        if action["skill"] != "set_gripper":
            return
        rb = self.session.h.rb
        previous, self.close, self.opened = self.close, None, None
        rows = acknowledged_steps(rb, rb.steps - result["actions"])
        if not rows or any(row.post_status != "ok" for row in rows):
            return
        sample = _sample(segment, rb, pose, gap)
        if action["gripper"] == "close":
            self.close = sample
        elif before and previous and _matches(segment["object"], previous["object"]):
            self.opened = dict(sample, **before)

    def _checkpoint(self, segment, kind, result, successor, pending, following):
        from .transfer import assess_lift, assess_release

        s = self.session
        rb = s.h.rb
        obj = segment["checkpoint_object"] or segment["object"]
        sample = self.close if kind == "held" else self.opened
        if not sample or not _matches(sample["object"], obj) or not _matches(segment["object"], obj):
            return _refuse("object_unconfirmed")
        if rb.steps <= sample["step"]:
            return _refuse("no_motion_since_gripper")
        rows = acknowledged_steps(rb, rb.steps - result["actions"])
        if not rows or any(r.post_status != "ok" for r in rows):
            return _refuse("incomplete_motion_evidence")
        if not self._refresh():
            return _refuse("fresh_observation_unavailable")
        verify = assess_lift if kind == "held" else assess_release
        evidence = verify(s, obj, sample)
        if not evidence["allow"]:
            return evidence
        if not successor:
            # No action was requested after this checkpoint. Never infer task completion.
            return dict(evidence, terminal_checkpoint=True)
        if kind == "held" and not _matches(successor["object"], obj):
            return _refuse("different_carry_object", physical=evidence)
        # A fresh TRACE request binds or updates the payload before any further move.
        # Never jump directly into contact, closure or release on a local endorsement.
        if any(c["profile"] != "transit" for c in successor["candidates"]):
            return _refuse("expected_guarded_transit", physical=evidence)
        for queued in (successor, *following):
            if any(c.get("anchor_id") in pending for c in queued["candidates"]):
                return _refuse("moved_anchor", physical=evidence)
            if queued["checkpoint"] != "none":
                break
        entry = measured_entry(s.motion, successor, *rb.eef_pose())
        if entry["status"] != "executable":
            return _refuse("infeasible_successor", physical=evidence)
        return dict(evidence, eligible=entry["eligible_candidate_indices"])

    def continuation(self, segment, action, result, successor, pending, entry, following=()):
        """Evaluate only an already requested transition. Return evidence even on a handoff."""
        if self.mode == "off":
            return False, None
        kind = segment["checkpoint"]
        if kind in ("held", "released") and result["ok"]:
            evidence = self._checkpoint(segment, kind, result, successor, pending, following)
        elif (kind == "none" and result["reason"] in ("segment_stall", "contact_timeout", "obstacle_clearance")
              and action["profile"] == "contact" and action["skill"] in ("move_to_pose", "move_relative", "approach")
              and successor and successor["candidates"][0]["gripper"] == "close"):
            from .approach import assess_approach
            kind = "approach"
            R, p = entry
            if (result.get("brake") or {}).get("brake_state") != "stopped" or not self._refresh():
                evidence = _refuse("motion_or_observation_unconfirmed")
            else:
                evidence = assess_approach(self.session, segment, action,
                                           dict(result, entry_rotation=R.tolist(), entry_xyz_m=p.tolist()), successor)
        else:
            return False, None
        choice = self._emit(segment, kind, evidence,
                            action="continue" if successor else "observe")
        return choice == "continue", evidence

    def replan(self, segment, result, start, entry):
        """Permit one new certified route after pure tracking deviation, never replay a relative move."""
        if self.mode == "off" or result["reason"] != "tube_exit":
            return None
        evidence, proposal = self._tracking_recovery(segment, result, start, entry)
        if self._emit(segment, "transit", evidence, action="replan") == "replan":
            return proposal

    def _tracking_recovery(self, segment, result, start, entry):
        s = self.session
        rb, motion = s.h.rb, s.motion
        # The executed endpoint's wire index names the route to resume. Untried peers stay as they were.
        choices, k = segment["candidates"], result.get("candidate")
        if k is None or choices[k]["profile"] != "transit":
            return _refuse("ambiguous_transit"), None
        c = choices[k]
        if c.get("fit_half_m"):
            return _refuse("destination_needs_new_fit"), None
        info = result.get("detail") or {}
        if (info.get("tracking_clear") is not True or info.get("brake_state") != "stopped"
                or "contact_detector" in info or info.get("hold_reason")
                or info.get("contact_body") or info.get("pinned_joint") or info.get("carry_hold_missed")
                or info.get("open_hold_missed") or not np.max(np.abs(rb.joint_vel()[:7])) < STOP_SPEED):
            return _refuse("unconfirmed_tracking_stop"), None
        rows = acknowledged_steps(rb, start)
        if (not rows or sum(r.post_status == "tube_exit" for r in rows) != 1
                or any(r.post_status not in ("tube_exit", "ok") for r in rows)
                or not np.array_equal(rows[-1].measured, rb.q())):
            return _refuse("unconfirmed_tracking_receipts"), None
        R0, p0 = entry
        target = np.array(c["xyz_m"], dtype=float)
        if c["skill"] == "move_relative":
            target += p0
        current = rb.eef_pose()[1]
        remaining = np.linalg.norm(target - current)
        progress = np.linalg.norm(target - p0) - remaining
        tube = info.get("tube", 0.)
        if not (tube > 0 and min(progress, remaining) > tube):
            return _refuse("insufficient_progress_or_distance"), None
        prior = s.h.held
        if not self._refresh() or s.h.held != prior:
            return _refuse("scene_or_grip_unconfirmed"), None
        if motion.gripper_command == "close":
            if prior is None or not self.close or not _matches(self.close["object"], segment["object"]):
                return _refuse("unknown_payload"), None
            from .transfer import assess_lift
            proof = assess_lift(s, self.close["object"], self.close)
            if not proof["allow"] or proof.get("requires_attachment"):
                return _refuse("unverified_carry", physical=proof), None
        elif motion.gripper_command != "open" or prior is not None:
            return _refuse("inconsistent_gripper"), None
        # The original entry defines both the relative target and the 'keep' orientation.
        quat = c.get("quaternion_wxyz") or s.protocol.pose_wxyz(R0, p0)[3:7]
        candidates = list(choices)
        candidates[k] = dict(c, skill="move_to_pose", xyz_m=target.tolist(), quaternion_wxyz=quat)
        return (dict(allow=True, reason="stopped_after_tracking_deviation", progress_m=float(progress),
                     remaining_m=float(remaining), original_request=result.get("request"), candidate=k,
                     target_xyz_m=target.tolist(), quaternion_wxyz=quat),
                dict(segment, candidates=candidates, _eligible_indices=[k]))
