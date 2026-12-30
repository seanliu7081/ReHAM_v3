"""Compile ranked world goals into joint postures, approach windows and a checked handoff."""
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np

from reham.geometry import rot_err
from reham.world.scene import ObjectModel, OCC, UNKNOWN
from traceplan.contract import EndCandidate

from .handoff import Handoff
from .manifold import (
    FALLBACK_HELD_YAW_DEG,
    FALLBACK_OPEN_ORBIT_DEG,
    FALLBACK_OPEN_YAW_DEG,
    coerce_orientation_freedom,
    expand_jaw_orbit,
    expand_yaw_free,
    manifold_candidates_for_freedom,
    rank_manifold_postures,
    solve_postures,
)
from .targets import APPROACH_RANGE_M, measured_entry, relay_accepts, resolve_target
from .trace import JOINT_SLACK, unique_goals


PIN_KEYS = ("pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "joint",
            "pinned_start", "start_margin_rad", "pin_reason")


@contextmanager
def contact_target(h, name, points):
    """Scope the terminal finger exemption to just the observed target material."""
    if not len(points):
        yield None
        return
    scene = h.scene
    oid = 2
    while oid in h.objects:
        oid += 1
    obj = ObjectModel(oid, name, name, "target", float(points[:, 2].min()), voxel_labels=True)
    obj.set_points(points)
    labels, shadow = scene.label.copy(), scene.shadow.copy()
    previous = h.id_map.get(name)
    h.objects[oid], h.id_map[name] = obj, oid
    try:
        scene.propagate_label(obj, radius_vox=1)
        solid = (scene.state == OCC) | scene.inferred
        within = np.zeros(scene.shape, bool)
        within[solid] = obj.inside(scene.centers[solid.ravel()], tol=.01)
        # Never clobber an independent observed obstacle's label.
        within &= (labels == 0) | (labels == obj.oid)
        scene.label[within] = obj.oid
        below = np.zeros(scene.shape[:2], bool)
        for k in reversed(range(scene.shape[2])):
            unknown = scene.state[:, :, k] == UNKNOWN
            below = within[:, :, k] | (below & unknown)
            scene.shadow[:, :, k][below & unknown] = obj.oid
        scene.label[scene.inferred & (scene.shadow == obj.oid)] = obj.oid
        scene.label[labels != 0] = labels[labels != 0]
        scene.shadow[shadow != 0] = shadow[shadow != 0]
        scene._touch()
        yield name
    finally:
        h.objects.pop(oid, None)
        if previous is None:
            h.id_map.pop(name, None)
        else:
            h.id_map[name] = previous
        # Observations during a timed flight can add *new* labels. Roll
        # back only the temporary object and its shadow in the same map.
        for field, prior in ((scene.label, labels), (scene.shadow, shadow)):
            mask = field == oid
            field[mask] = prior[mask]
        scene._touch()


def postures(model, R, p, start, finger, deadline=None):
    """Prefer the native nearest safe solution and its most separated alternative."""
    return solve_postures(model, R, p, start, finger, deadline=deadline)


def flip_fallback(held, command, safe):
    """Only an empty open hand without a safe upright posture may flip its wrist."""
    return held is None and command == "open" and not safe


def compile_ends(motion, goals, q, finger, entity, *, allow_standoff=True, freedoms=None):
    """Offer nominal then sliding endpoints per seed, with all upright candidates before flips."""
    h = motion.h
    upright, fallback, flips = [], [], []
    deadline = perf_counter() + h.tm.remaining_ms() / 1000. if hasattr(h.tm, "remaining_ms") else None
    active_freedoms = freedoms if freedoms is not None else (getattr(motion, "_active_goal_freedoms", None) or {})
    slides = (0., APPROACH_RANGE_M) if allow_standoff else (0.,)
    for index, R, p in unique_goals(goals):
        freedom = coerce_orientation_freedom(active_freedoms.get(index))
        if freedom.mode in ("yaw_free", "orbit"):
            if deadline is not None and perf_counter() >= deadline:
                raise motion.transit_failure("certificate_deadline", require_reobserve=True)
            att = getattr(getattr(h, "checker", None), "attached", None)
            up_site = getattr(att, "up_site", None) if (h.held is not None and att is not None) else None
            cands = manifold_candidates_for_freedom(R, freedom, up_site=up_site)
            oid = getattr(h, "id_map", {}).get(entity) if entity else None
            exclude = () if oid is None else (oid,)
            ranked = rank_manifold_postures(
                h.rm,
                getattr(h, "checker", None),
                cands,
                p,
                q[:7],
                finger,
                exclude=exclude,
                max_ends=8,
                deadline=deadline,
                entity=entity,
                v3_index=index,
            )
            if ranked:
                for base_end in ranked:
                    for slide in slides:
                        end = EndCandidate(
                            base_end.R,
                            base_end.p,
                            q=base_end.q,
                            approach=base_end.approach,
                            standoff=slide,
                            entity=entity,
                        )
                        end.v3_index = index
                        end.end_meta = dict(base_end.end_meta)
                        upright.append(end)
                continue
            for slide in slides:
                end = EndCandidate(R, p, q=None, approach=R[:, 2], standoff=slide, entity=entity)
                end.v3_index = index
                end.end_meta = {"yaw_deg": 0.0, "orbit_deg": 0.0, "relaxed_deg": 0.0}
                upright.append(end)
            if flip_fallback(h.held, motion.gripper_command, False):
                R_flip = R @ np.diag([-1., -1., 1.])
                if deadline is not None and perf_counter() >= deadline:
                    raise motion.transit_failure("certificate_deadline", require_reobserve=True)
                seeds, margin, safe = postures(h.rm, R_flip, p, q[:7], finger, deadline)
                flips.append(dict(candidate=index, original_ik_margin_rad=None, R=R_flip,
                                  flipped_ik_margin_rad=margin, flipped_safe_ik=safe, flipped_ik=bool(seeds)))
                for seed in seeds or [None]:
                    for slide in slides:
                        end = EndCandidate(R_flip, p, q=seed, approach=R_flip[:, 2], standoff=slide, entity=entity)
                        end.v3_index = index
                        fallback.append(end)
            continue

        original = None
        for flipped in (False, True):
            if flipped:
                R = R @ np.diag([-1., -1., 1.])
            if deadline is not None and perf_counter() >= deadline:
                raise motion.transit_failure("certificate_deadline", require_reobserve=True)
            seeds, margin, safe = postures(h.rm, R, p, q[:7], finger, deadline)
            if flipped:
                flips.append(dict(candidate=index, original_ik_margin_rad=original, R=R,
                                  flipped_ik_margin_rad=margin, flipped_safe_ik=safe, flipped_ik=bool(seeds)))
            for seed in seeds or [None]:
                for slide in slides:
                    end = EndCandidate(R, p, q=seed, approach=R[:, 2], standoff=slide, entity=entity)
                    end.v3_index = index
                    (fallback if flipped else upright).append(end)
            if flipped or not flip_fallback(h.held, motion.gripper_command, safe):
                break
            original = margin
    for offer in flips:
        offer["upright_ends_before"] = len(upright)
    return upright + fallback, flips


class TransitPolicy:
    """Shared world-goal planner. Robot-specific evidence and errors are inputs."""

    def _transit_grip(self, robot):
        gap = robot.finger_opening()
        if reason := self._gap_event(gap):
            raise self.transit_failure(reason, measured_gap_mm=1000. * gap)
        return False

    def _stabilize_grip(self):
        if self.gripper_command != "close" or self.h.held is not None or self.rb.finger_opening() <= .002:
            return None
        R, p = self.rb.eef_pose()
        for _ in range(4):
            if len(self.gaps) == 5 and min(self.gaps) > .002 and np.ptp(self.gaps) <= self.gap_tolerance_m:
                return None
            result = self._contact({"skill": "wait", "max_steps": 5}, R, p, self.grasp_name)
            if not result[0]:
                return result
        if not self.gaps or (min(self.gaps) > .002 and np.ptp(self.gaps) > self.gap_tolerance_m):
            return False, "gripper_unsettled", {"range_mm": 1000.*np.ptp(self.gaps) if self.gaps else None}

    def _can_manifold_fallback(
        self,
        goals,
        ends,
        rejected,
        allow_manifold_fallback,
        entry_steps,
        entry_q,
        transit_t0,
        initial_budget_ms,
    ) -> bool:
        h = self.h
        rm = getattr(h, "rm", None)
        tm = getattr(h, "tm", None)
        if not callable(getattr(rm, "solve_ik", None)):
            return False
        if allow_manifold_fallback is not None:
            enabled = bool(allow_manifold_fallback)
        else:
            explicit = getattr(self, "enable_manifold_fallback", None)
            if explicit is not None:
                enabled = bool(explicit)
            else:
                enabled = (
                    callable(getattr(tm, "remaining_ms", None))
                    and (
                        callable(getattr(rm, "site_pose", None))
                        or callable(getattr(getattr(h, "checker", None), "clearance", None))
                    )
                )
        if not enabled:
            return False
        if getattr(self.rb, "steps", 0) != entry_steps or not np.array_equal(self.rb.q(), entry_q):
            return False
        active_freedoms = getattr(self, "_active_goal_freedoms", None) or {}
        if all(coerce_orientation_freedom(active_freedoms.get(idx)).mode in ("yaw_free", "orbit")
               for idx, _, _ in unique_goals(goals)):
            return False
        last_move = getattr(h, "last_move", None) or {}
        if last_move.get("status") == "void_certificate":
            return False
        res_kind = last_move.get("result", "no_path")
        why_info = last_move.get("why") or {}
        if why_info.get("kind") in ("budget_exhausted", "insufficient_observation"):
            return False
        if res_kind not in ("no_path", "not_certifiable"):
            return False
        if res_kind == "not_certifiable":
            limits = rm.limits[:7]
            unsafe_ik = any(
                e.q is None or float(np.minimum(e.q[:7] - limits[:, 0], limits[:, 1] - e.q[:7]).min()) < JOINT_SLACK
                for e in ends
            )
            ik_or_end = why_info.get("kind") in ("no_arm_posture", "arm", "end_blocked") or any(
                (v or {}).get("reason") == "no_posture" for v in (rejected or {}).values()
            )
            if not (unsafe_ik or ik_or_end):
                return False
        rem_ms = self._remaining_fallback_ms(transit_t0, initial_budget_ms)
        return rem_ms > 20.0

    def _remaining_fallback_ms(self, transit_t0, initial_budget_ms) -> float:
        tm = getattr(self.h, "tm", None)
        tm_rem = float(tm.remaining_ms()) if callable(getattr(tm, "remaining_ms", None)) else 1000.0
        if initial_budget_ms is None:
            return tm_rem
        elapsed_ms = 1000.0 * (perf_counter() - transit_t0)
        return min(tm_rem, max(0.0, float(initial_budget_ms) - elapsed_ms))

    def _run_manifold_fallback(
        self,
        goals,
        q,
        finger,
        entity,
        name,
        *,
        allow_standoff,
        transit_t0,
        initial_budget_ms,
    ):
        h = self.h
        active_freedoms = getattr(self, "_active_goal_freedoms", None) or {}
        holding_obj = (
            h.held is not None
            or getattr(getattr(h, "checker", None), "attached", None) is not None
            or bool(getattr(self, "_thin_attached", False))
        )
        att = getattr(getattr(h, "checker", None), "attached", None)
        up_site = getattr(att, "up_site", None) if (h.held is not None and att is not None) else None
        oid = getattr(h, "id_map", {}).get(entity) if entity else None
        exclude = () if oid is None else (oid,)
        slides = (0., APPROACH_RANGE_M) if allow_standoff else (0.,)

        rem_ms = self._remaining_fallback_ms(transit_t0, initial_budget_ms)
        ik_deadline = perf_counter() + 0.5 * rem_ms / 1000.0
        fb_ends: list[EndCandidate] = []
        for index, R, p in unique_goals(goals):
            if coerce_orientation_freedom(active_freedoms.get(index)).mode in ("yaw_free", "orbit"):
                continue
            if holding_obj:
                cands = expand_yaw_free(R, up_site=up_site, yaw_offsets_deg=FALLBACK_HELD_YAW_DEG)
                if not cands and up_site is not None:
                    cands = expand_yaw_free(R, up_site=None, yaw_offsets_deg=FALLBACK_HELD_YAW_DEG)
            elif self.gripper_command == "open":
                cands = (
                    expand_yaw_free(R, yaw_offsets_deg=FALLBACK_OPEN_YAW_DEG)
                    + expand_jaw_orbit(R, orbit_offsets_deg=FALLBACK_OPEN_ORBIT_DEG)
                )
            else:
                cands = []
            if not cands:
                continue
            ranked = rank_manifold_postures(
                h.rm,
                getattr(h, "checker", None),
                cands,
                p,
                q[:7],
                finger,
                exclude=exclude,
                max_ends=6,
                deadline=ik_deadline,
                entity=entity,
                v3_index=index,
            )
            for base_end in ranked:
                for slide in slides:
                    end = EndCandidate(
                        base_end.R,
                        base_end.p,
                        q=base_end.q,
                        approach=base_end.approach,
                        standoff=slide,
                        entity=entity,
                    )
                    end.v3_index = index
                    end.end_meta = dict(base_end.end_meta)
                    fb_ends.append(end)

        if not fb_ends:
            return None, {}
        rem_after_ik = self._remaining_fallback_ms(transit_t0, initial_budget_ms)
        if rem_after_ik <= 5.0:
            return None, {}
        prior_last_move = getattr(h, "last_move", None)
        has_budget_attr = hasattr(h.tm, "budget_ms")
        old_budget = getattr(h.tm, "budget_ms", None)
        if has_budget_attr and old_budget is not None:
            h.tm.budget_ms = max(1.0, min(float(old_budget), rem_after_ik))
        try:
            res = h.tm.move(
                fb_ends,
                "v3_transit",
                grip=self.rb.grip_cmd,
                finger=finger,
                entity=entity,
                approach=fb_ends[0].approach,
                goal_near=bool(name),
                keep_ends=len(fb_ends),
            )
        finally:
            if has_budget_attr and old_budget is not None:
                h.tm.budget_ms = old_budget
        if res is None:
            if prior_last_move is not None:
                h.last_move = prior_last_move
            return None, {}
        return res, getattr(h.tm, "end_rejections", {})

    def _transit(self, goals, name, *, next_segment=None, allow_standoff=True, allow_manifold_fallback=None):
        self._obstacle_stop = None
        if refusal := self._stabilize_grip():
            return refusal
        self._refresh()
        h = self.h
        if not self._attach(name):
            return False, "payload_not_visible", {}
        points = self._object_points(name, np.asarray([g[2] for g in goals])) if name and h.held is None else ()
        q = self.rb.q()
        entry_steps = getattr(self.rb, "steps", 0)
        finger = float(np.clip((q[7] - q[8]) / 2, -.005, .04))
        offers = []
        try:
            with contact_target(h, name, points) as entity:
                if not h.tm.begin_search():
                    return False, "certificate_deadline", {"require_reobserve": True}
                transit_t0 = perf_counter()
                initial_budget_ms = (
                    float(h.tm.remaining_ms()) if callable(getattr(h.tm, "remaining_ms", None)) else None
                )
                ends, offers = compile_ends(self, goals, q, finger, entity, allow_standoff=allow_standoff)
                result = h.tm.move(ends, "v3_transit", grip=self.rb.grip_cmd, finger=finger,
                                   entity=entity, approach=ends[0].approach, goal_near=bool(name),
                                   keep_ends=len(ends))
                rejected = getattr(h.tm, "end_rejections", {})
                self._log_flips(offers, "arrived" if result is not None else "no_path")
                if result is None and self._can_manifold_fallback(
                    goals, ends, rejected, allow_manifold_fallback, entry_steps, q, transit_t0, initial_budget_ms
                ):
                    fb_res, fb_rejected = self._run_manifold_fallback(
                        goals,
                        q,
                        finger,
                        entity,
                        name,
                        allow_standoff=allow_standoff,
                        transit_t0=transit_t0,
                        initial_budget_ms=initial_budget_ms,
                    )
                    if fb_res is not None:
                        result, rejected = fb_res, fb_rejected
                if result is None:
                    return False, "no_path", dict(detail=h.last_move, end_rejections=rejected)
                ok, why, detail = self._arrival(next_segment)
                if rejected:
                    detail["end_rejections"] = rejected
                return ok, why, detail
        except self.transit_failure as exc:
            self._log_flips(offers, exc.reason)
            return False, exc.reason, self._failure_details(exc.info)
        except getattr(self, "interrupts", ()):
            try:
                self._log_flips(offers, "episode_end")
            except Exception:
                pass  # A reporting failure cannot replace a host interruption.
            raise

    @staticmethod
    def _failure_details(info):
        """Expose the same measured pin evidence to the agent for any interrupted transit."""
        details = info.get("detail") if isinstance(info, dict) else None
        if isinstance(details, dict):
            return {**info, **{k: details[k] for k in PIN_KEYS if k in details}}
        return info

    def _arrival(self, successor):
        tm = self.h.tm
        _, resp, end = tm.last_executed
        R, p = self.rb.eef_pose()
        s = float(resp.standoff or 0.)
        result = dict(arrival_state="at_standoff" if s > 0 else "at_target",
                      target_xyz_m=end.p.tolist(), requested_pose_wxyz=self.bridge.pose_wxyz(end.R, end.p),
                      realized_pose_wxyz=self.bridge.pose_wxyz(R, p),
                      position_error_m=float(np.linalg.norm(p-end.p)),
                      orientation_error_rad=float(np.linalg.norm(rot_err(R,end.R))),
                      standoff_m=s, nominal_pose_m=end.p.tolist(),
                      standoff_rotation=end.R.tolist(), standoff_target_m=(end.p - s * end.approach).tolist())
        meta = getattr(end, "end_meta", None)
        if isinstance(meta, dict) and float(meta.get("relaxed_deg", 0.0)) > 1e-6:
            result["manifold_relaxed_deg"] = round(float(meta["relaxed_deg"]), 2)
        self._standoff_relay = Handoff.after_transit(end, s)
        entry = result["next_entry"] = measured_entry(self, successor, R, p)
        if successor is not None and self._standoff_relay is not None:
            self._standoff_relay = replace(self._standoff_relay, eligible=tuple(entry["eligible_candidate_indices"]))
        return True, "arrived", result

    def candidate_pose(self, candidate, R0, p0):
        R, p, limits, accepted = resolve_target(self, candidate, R0, p0)
        relay = getattr(self, "_standoff_relay", None)
        allowed = accepted or relay_accepts(self, relay, candidate, R0, p0, R, p, limits)
        return (R, p) if allowed else None

    def _log_flips(self, flips, transit_result):
        """v9 F5 logging (events.jsonl only): each flipped-wrist offer of one transit with the best IK joint margin of
        the requested and of the flipped orientation, and whether TRACE certified a flipped end of that candidate
        (h.tm.last_end, set just before its execution, so certified == executed), and whether it arrived."""
        h = self.h
        end = getattr(getattr(h, "tm", None), "last_end", None)
        while flips:
            offer = flips.pop(0)
            R_flip = offer.pop("R")
            chosen = bool(end is not None and getattr(end, "v3_index", None) == offer["candidate"]
                          and np.allclose(np.asarray(end.R, float), R_flip))
            if hasattr(h, "log"):
                h.log("v9_f5_flip_fallback", **offer, certified=chosen, executed=chosen,
                      arrived=chosen and transit_result == "arrived", transit_result=transit_result)

    def _carry_relay(self, relay, segment):
        """v9 F3 (Rev 6.3): after a segment that does not move the hand (set_gripper, wait), the relay goes on to the
        next segment when the measured hand is still within v8's arrival tolerance (2 mm, 0.04 rad) of the certified
        standoff pose; otherwise (e.g. an F0 retreat moved it) it is dropped. Logged as v9_f3_relay_carry."""
        R1, p1 = self.rb.eef_pose()
        kept, position_error, rotation_error = relay.stays(R1, p1)
        kept = kept and relay.valid_for(self)
        if kept:
            self._standoff_relay = relay.carried_on()
        if hasattr(self.h, "log"):
            self.h.log("v9_f3_relay_carry", kept=bool(kept), carried_segments=relay.carried + int(kept),
                       position_error_m=round(position_error, 5),
                       rotation_error_rad=None if rotation_error is None else round(rotation_error, 4),
                       skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]])
