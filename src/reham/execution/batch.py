"""Typed intentions bound to a single exposure. Coordinates stay symbolic until execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
from math import isfinite
from typing import Literal

from reham.contracts import OrientationFreedom


class _FreedomPayload(dict):
    """JSON-serializable dict mirror of OrientationFreedom supporting attribute access."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __deepcopy__(self, memo):
        return _FreedomPayload({k: deepcopy(v, memo) for k, v in self.items()})


def serialize_freedom(freedom: OrientationFreedom) -> _FreedomPayload:
    return _FreedomPayload(asdict(freedom))


def _parse_freedom(raw, rotation, profile) -> OrientationFreedom:
    if raw is None:
        mode = "keep" if rotation == "keep" else "down" if rotation == "down" else "exact"
        return OrientationFreedom(mode=mode)
    if isinstance(raw, OrientationFreedom):
        freedom = raw
    elif isinstance(raw, dict):
        mode = raw.get("mode")
        if mode not in ("exact", "keep", "down", "yaw_free", "orbit"):
            raise ValueError("unknown orientation freedom mode")
        yaw_half = raw.get("yaw_half_range_rad", 0.0)
        orbit_half = raw.get("orbit_half_range_rad", 0.0)
        tilt_tol = raw.get("upright_tilt_tol_rad", 0.1745)
        for v in (yaw_half, orbit_half, tilt_tol):
            if type(v) not in (int, float) or not isfinite(v) or v < 0.0:
                raise ValueError("invalid orientation freedom angle")
        freedom = OrientationFreedom(
            mode=mode,
            yaw_half_range_rad=float(yaw_half),
            orbit_half_range_rad=float(orbit_half),
            upright_tilt_tol_rad=float(tilt_tol),
        )
    else:
        raise ValueError("invalid orientation freedom")
    if freedom.mode in ("yaw_free", "orbit"):
        if profile != "transit":
            raise ValueError("contact moves cannot use orientation freedom")
        if rotation == "keep":
            raise ValueError("orientation freedom requires an explicit nominal rotation")
    elif (freedom.mode == "keep") != (rotation == "keep"):
        raise ValueError("inconsistent keep orientation freedom")
    return freedom


def _vector(values, size):
    if len(values) != size or any(type(x) not in (float, int) or not isfinite(x) for x in values):
        raise ValueError(f"expected {size} finite coordinates")
    return tuple(map(float, values))


@dataclass(frozen=True)
class Target:
    reference: Literal["world", "entry", "anchor"]
    xyz_m: tuple[float, float, float]   # absolute position, entry delta, or anchor offset
    anchor_id: str | None
    source_frame_id: int
    rotation: Literal["keep", "down", "quaternion"]
    hand_wxyz: tuple[float, float, float, float] | None
    orientation_freedom: OrientationFreedom = OrientationFreedom(mode="keep")

    @classmethod
    def parse(cls, data, frame_id, source):
        anchor = data.get("anchor_id")
        position = data["xyz_m"]
        q = data.get("quaternion_wxyz")
        rotation = source.get("rotation", "keep" if q is None else "quaternion")
        if rotation not in ("keep", "down", "quaternion") or (rotation == "keep") != (q is None):
            raise ValueError("unknown or inconsistent rotation intent")
        freedom = _parse_freedom(data.get("orientation_freedom"), rotation, data["profile"])
        if anchor is not None:
            if position is not None or data["skill"] != "move_to_pose" or not anchor:
                raise ValueError("ambiguous anchor reference")
            reference, position = "anchor", data["offset_xyz_m"]
        else:
            reference = "world" if data["skill"] == "move_to_pose" else "entry"
        exposure = source.get("frame_id", frame_id)
        if type(exposure) is not int or not 0 <= exposure <= frame_id:
            raise ValueError("anchor must come from the current or an earlier frame")
        return cls(reference, _vector(position, 3), anchor, exposure, rotation,
                   None if q is None else _vector(q, 4), freedom)


@dataclass(frozen=True)
class Candidate:
    index: int
    skill: Literal["move_to_pose", "move_relative", "approach", "wait", "set_gripper"]
    profile: Literal["transit", "contact"]
    gripper: Literal["open", "close", "keep"]
    max_steps: int | None
    target: Target | None
    directional: bool
    fit_half_m: tuple[float, float] | None = None

    @classmethod
    def parse(cls, index, data, frame_id, source, directional):
        skill, profile, grip = data["skill"], data["profile"], data["gripper"]
        steps = data["max_steps"]
        # The contact controller determines the motion deadline from the measured
        # entry and drive response. Only waits request a duration on the wire.
        timed_move = profile == "contact" and skill in ("move_to_pose", "move_relative", "approach")
        if profile not in ("contact", "transit") or not (
                (timed_move and steps is None) or (type(steps) is int and 1 <= steps <= 120)):
            raise ValueError("invalid motion profile or step budget")
        if skill in ("move_to_pose", "move_relative", "approach"):
            if grip != "keep" or (skill == "approach" and profile != "contact"):
                raise ValueError("invalid arm command")
            target = Target.parse(data, frame_id, source)
        elif (skill == "wait" and grip == "keep") or (skill == "set_gripper" and grip in ("open", "close")):
            if any(data.get(k) is not None for k in ("xyz_m", "quaternion_wxyz", "anchor_id", "orientation_freedom")):
                raise ValueError("non-motion candidate cannot carry a target")
            target = None
        else:
            raise ValueError("invalid command")
        fit = data.get("fit_half_m")
        if fit is not None:
            fit = _vector(fit, 2)
            if skill != "move_to_pose" or profile != "transit" or not 0. < min(fit) <= max(fit) <= 1.:
                raise ValueError("invalid destination footprint")
        return cls(index, skill, profile, grip, steps, target, directional, fit)

    def pending(self):
        """Expose only the symbolic intent, including its observation domain."""
        item = dict(index=self.index, skill=self.skill, profile=self.profile, gripper=self.gripper,
                    max_steps=self.max_steps, directional=self.directional)
        if self.fit_half_m:
            item["fit_half_m"] = list(self.fit_half_m)
        if target := self.target:
            item.update(reference=target.reference, anchor_id=target.anchor_id,
                        source_frame_id=target.source_frame_id,
                        rotation=target.rotation, quaternion_wxyz=target.hand_wxyz)
            item["offset_xyz_m" if target.reference == "anchor" else "xyz_m"] = list(target.xyz_m)
            if target.orientation_freedom.mode not in ("exact", "keep", "down"):
                item["orientation_freedom"] = serialize_freedom(target.orientation_freedom)
        return item

    def command(self):
        """Lower a typed candidate to the control API without resolving its reference."""
        result = dict(skill=self.skill, profile=self.profile, gripper=self.gripper, max_steps=self.max_steps,
                      xyz_m=None, quaternion_wxyz=None, observation_after=False, route=None)
        if self.fit_half_m:
            result["fit_half_m"] = list(self.fit_half_m)
        if self.target is not None:
            target = self.target
            result.update(anchor_id=target.anchor_id, offset_xyz_m=None)
            result["offset_xyz_m" if target.reference == "anchor" else "xyz_m"] = list(target.xyz_m)
            if target.hand_wxyz is not None:
                result["quaternion_wxyz"] = list(target.hand_wxyz)
            if target.orientation_freedom.mode not in ("exact", "keep", "down"):
                result["orientation_freedom"] = serialize_freedom(target.orientation_freedom)
        return result


@dataclass(frozen=True)
class Segment:
    id: str
    object: str | None
    checkpoint: Literal["none", "observe", "held", "released"]
    checkpoint_object: str | None
    candidates: tuple[Candidate, ...]
    appearance_query: str | None = None

    def command(self):
        result = dict(id=self.id, object=self.object, checkpoint=self.checkpoint,
                      checkpoint_object=self.checkpoint_object, candidates=[c.command() for c in self.candidates])
        if self.appearance_query is not None:
            result["appearance_query"] = self.appearance_query
        return result


@dataclass(frozen=True)
class ActionBatch:
    frame_id: int
    status: Literal["execute", "measure", "finish", "blocked"]
    actions: tuple[Segment, ...]
    measurements: tuple[dict, ...]
    obstacle_map: dict | None
    directional: frozenset[tuple[str, int]]

    @property
    def segments(self):
        return tuple(s.command() for s in self.actions)

    @classmethod
    def parse(cls, answer, frame_id, directional=()):
        if type(frame_id) is not int or frame_id < 0 or answer.get("frame_id", frame_id) != frame_id:
            raise ValueError("response frame mismatch")
        state = answer["status"]
        segments = answer["segments"]
        queries = tuple(deepcopy(answer["measurements"]))
        if state not in ("execute", "measure", "finish", "blocked"):
            raise ValueError(f"unknown batch status {state}")
        if (state == "execute") != bool(segments) or len(segments) > 24:
            raise ValueError("only executable batches can contain nonempty segments")
        if state == "measure" and not queries or state in ("blocked", "finish") and queries:
            raise ValueError("inconsistent measurement batch")
        if len(queries) > 8 or any(q["frame_id"] != frame_id for q in queries):
            raise ValueError("measurement frame mismatch or too many measurements")
        directional = frozenset(map(tuple, answer.get("directional", directional)))
        intents = answer.get("intents", {})
        actions = []
        for s in segments:
            sid = s["id"]
            if not 1 <= len(s["candidates"]) <= 3 or s["checkpoint"] not in ("none", "observe", "held", "released"):
                raise ValueError("invalid candidates or checkpoint")
            appearance_query = s.get("appearance_query")
            if appearance_query is not None and (
                not isinstance(appearance_query, str) or not 1 <= len(appearance_query.strip()) <= 160
            ):
                raise ValueError("invalid appearance query")
            metadata = intents.get(sid, [{}] * len(s["candidates"]))
            candidates = tuple(Candidate.parse(i, c, frame_id, metadata[i], (sid, i) in directional)
                               for i, c in enumerate(s["candidates"]))
            actions.append(Segment(sid, s["object"], s["checkpoint"], s["checkpoint_object"],
                                   candidates, appearance_query))
        _validate_destinations(actions)
        return cls(frame_id, state, tuple(actions), queries, deepcopy(answer["obstacle_map"]), directional)


def _validate_destinations(actions):
    """A fit request covers one transit, optional vertical descents and its named release.

    Errors name the ops line (one segment per line) and the rule it breaks.
    """
    for i, segment in enumerate(actions):
        if not any(c.fit_half_m for c in segment.candidates):
            continue
        if len(segment.candidates) != 1 or not segment.object or segment.checkpoint != "none":
            raise ValueError(f"ops[{i}]: fit requires a single named carry without a checkpoint")
        for j, following in enumerate(actions[i + 1:], i + 1):
            if segment.object != following.object or len(following.candidates) != 1:
                raise ValueError(f"ops[{j}]: fit at ops[{i}] and its release must refer to the same object")
            c = following.candidates[0]
            if c.gripper == "open":
                break
            if following.checkpoint != "none":
                raise ValueError(f"ops[{j}]: no checkpoint (@obs, @held or @rel) may pause between fit at ops[{i}] "
                                 f"and its open, which checks the measured fit before opening")
            if (c.profile != "contact" or c.skill != "move_relative" or c.target.hand_wxyz is not None
                    or c.target.xyz_m[:2] != (0., 0.) or c.target.xyz_m[2] >= 0):
                raise ValueError(f"ops[{j}]: only vertical downward C d with keep may precede the fit release")
        else:
            raise ValueError(f"ops[{i}]: fit requires a queued open")


class TransitObstacleMap:
    """A model's latest transit exclusions. Reuse preserves the evidence timestamp."""

    def __init__(self):
        self._route = {"avoid_boxes": [], "clearance_m": 0.0}
        self.revision = 0
        self.updated_at_step = None

    def update(self, value, step):
        if value is None:
            return
        self._route = deepcopy({k: value[k] for k in self._route})
        self.revision += 1
        self.updated_at_step = int(step)

    def snapshot(self):
        return dict(**deepcopy(self._route), revision=self.revision, updated_at_step=self.updated_at_step,
                    source="model_estimate" if self.revision else "uninitialized")
