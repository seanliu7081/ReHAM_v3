"""Model-visible pure API & hardware specification prompts, schemas and digests for RoboLab evaluation modes.

Two evaluation modes are supported:
- ``unlimited`` (default): No early ``done``/``block`` exit; ``s`` is restricted to ``["exec", "meas"]`` and the
  policy keeps working until the simulator environment terminates on ``success`` or step/time budget runs out.
- ``self_report``: Agent-reported termination enabled; ``s`` allows ``["exec", "meas", "done", "block"]`` with a
  settled finish review before ``done`` is accepted.
"""
import hashlib
import json

EVAL_MODES = ("unlimited", "self_report")
_STATUS = {"exec": "execute", "meas": "measure", "done": "finish", "block": "blocked"}
FORMAT_NAME = "reham_action_batch"

_HEADER = (
    "Robot manipulation interface. Choose all perception queries, manipulation strategies, poses and actions directly "
    "from the task, 3-view RGB images, calibration and execution feedback. Return one JSON object {s, why, meas, ops, boxes} "
    "(why briefly states the decisive observation)."
)

_STATUS_LINE_UNLIMITED = (
    "There is no early done or block exit: the environment automatically detects completion once all required task "
    "conditions hold steadily, so keep working until the environment terminates or step budget runs out. Once all task "
    "conditions hold steadily (with placed objects released and clear of the hand, or a lifted target clear of its "
    "support), the simulator ends the episode automatically."
)

_STATUS_LINE_SELF_REPORT = (
    "s=done requests completion (reviewed after settling via finish_settle_review). s=block means no useful recovery "
    "remains. Both have empty meas and ops."
)

_PURE_API_BODY = """Coordinate frames & hardware calibration:
- World/base axes: +X forward, +Y left, -Y right, +Z up. Image pixels: integer centres (u right, v down) on displayed geometry.cameras views.
- robot_pose_wxyz: [x,y,z, qw,qx,qy,qz, closure_fraction] at grip_site in world metres.
- Gripper (geometry.gripper, metres): +Z_hand = approach_axis_hand, +Y_hand = jaw_axis_hand; open gap = nominal_open_inner_gap_m; closing sweeps distal tips forward by up to max_tip_ahead_of_grip_site_during_closing_m.
- Step clock: only executed control steps consume context.budget.steps_remaining; reasoning, meas and planning consume 0 steps (each s=meas turn adds one model roundtrip).
- boxes: null retains prior transit exclusions; on s=exec only, {"c":0..0.20,"b":[[x0,y0,z0,x1,y1,z1],...]} sets 0..4 optional world avoid boxes (empty b clears). Protocol errors execute nothing; fix the rejected line.

meas line syntax (0..8 on s=exec, 1..8 on s=meas; unique short id without "__" prefix):
- "id: [inspect] [point] VIEW u,v [box=x0,y0,x1,y1] [q=text]" (creates point anchor unless inspect; q=text runs SAM mask, otherwise calibrated depth).
- "id: surface VIEW [u,v] [box=x0,y0,x1,y1] [q=text]" (requires u,v, box, or q=text; box is right/bottom exclusive).
- "id: segment VIEW [box=x0,y0,x1,y1] q=text" (no pixel).
  Spatial measurements return calibrated 3D local_geometry and, when multi-view mask fusion succeeds, multiview_geometry (recommended_jaw_down_yaw_deg, observed_spans_m, jaw_graspable_width_m, height_above_support_m).
- "id: pose_from_axes TARGET approach=ax,ay,az jaw=jx,jy,jz [profile=transit|contact]" (read-only quaternion_wxyz + IK/margin/static clearance).
- "id: check_pose TARGET ROT [profile=transit|contact]" (read-only IK/margin/static clearance).
- "id: preview TARGET ROT [profile=transit|contact] [obj=name]" (read-only single-move plan_ok, certified, estimated_steps, end_pose_wxyz, blocking witnesses).
  In pose queries TARGET is x,y,z or @id+dx,dy,dz (or @id; id without "__" prefix, from active_anchors or an earlier point in the same meas list).

ops line syntax (1..24 lines on s=exec, empty on s=meas; 1..3 motion alternatives separated by " | ", not mixed with open/close/wait):
- Motion: "T|C [d|a] TARGET [ROT]" where T = whole-arm collision-checked TRACE transit (envelope 1 m / 3.15 rad), C = local compliant contact (envelope .08 m / .5 rad; "d" = world displacement from segment entry; "a" = contact approach displacement). Motion preserves gripper state.
- Absolute TARGET in ops: x,y,z or @id+dx,dy,dz (must include "+dx,dy,dz", e.g. "@id+0,0,0" when offset is zero; |offset| <= .50 m/axis; id without "__" prefix in active_anchors or inline point).
- Rectangular fit transit: "T fit=rx,ry x,y,z [ROT] obj=name" (single absolute T, no "|" or checkpoint, followed by >=0 "C d 0,0,-dz keep obj=name" then "open obj=name").
- ROT: omitted or keep (entry orientation), down0 (calibrated vertical), downYaw (degrees about world +Z, e.g. down90), q=w,x,y,z (unit hand quaternion), or ax=ax,ay,az:jx,jy,jz (+Z_hand:+Y_hand world vectors, auto-orthogonalized). On T (and transit preview) only, ROT also accepts bare yaw_free, downYaw:yaw_free (or q=...:yaw_free or ax=...:yaw_free), and downYaw:orbit (or q=...:orbit or ax=...:orbit); never combine keep with :yaw_free or :orbit. C requires exact rotation without freedom suffixes.
- Gripper / hold: "open", "close", or "wait N" (N in 1..120 control steps).
- Optional segment-level suffixes (placed at most once at the very end of the ops line AFTER all " | " alternatives, e.g. "T @p+0,0,.08 down0:orbit | T @p+0,0,.08 down90:orbit obj=item @obs"): "obj=name", "seg=query", "@obs" | "@held" | "@rel" (or "@held=other_name"; pauses queue for a 3-view RGB review with remaining segments in queue_remaining).
Feedback fields: close_check, thin_check, grip_lost (fingers back at closed stop), heavy_end_dir_world (unit vector toward heavier side on stalled/tilted lift), hand_motion_toward_limit (world motion direction driving deeper into a joint limit)."""

INSTRUCTIONS_UNLIMITED = f"{_HEADER}\n{_STATUS_LINE_UNLIMITED}\n\n{_PURE_API_BODY}"
INSTRUCTIONS_SELF_REPORT = f"{_HEADER}\n{_STATUS_LINE_SELF_REPORT}\n\n{_PURE_API_BODY}"
INSTRUCTIONS = INSTRUCTIONS_UNLIMITED


def _validate_eval_mode(eval_mode: str) -> str:
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"unknown eval_mode {eval_mode!r}, expected one of {EVAL_MODES}")
    return eval_mode


def instructions_for(eval_mode: str = "unlimited") -> str:
    mode = _validate_eval_mode(eval_mode)
    return INSTRUCTIONS_UNLIMITED if mode == "unlimited" else INSTRUCTIONS_SELF_REPORT


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _string(limit=64):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def _vector_schema(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


def harness_schema(eval_mode: str = "unlimited"):
    mode = _validate_eval_mode(eval_mode)
    allowed_s = ["exec", "meas"] if mode == "unlimited" else list(_STATUS)
    line = {"type": "string", "minLength": 1}
    boxes = _object({"c": {"type": "number", "minimum": 0, "maximum": .2},
                     "b": {"type": "array", "items": _vector_schema(6), "maxItems": 4}})
    return _object({"s": {"type": "string", "enum": allowed_s}, "why": _string(500),
                    "meas": {"type": "array", "items": line, "maxItems": 8},
                    "ops": {"type": "array", "items": line, "maxItems": 24}, "boxes": _nullable(boxes)})


def protocol_hash(eval_mode: str = "unlimited"):
    data = json.dumps([instructions_for(eval_mode), harness_schema(eval_mode)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()
