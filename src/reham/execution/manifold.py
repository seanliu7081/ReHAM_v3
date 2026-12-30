"""Task-manifold goal orientation generators and joint-clearance posture ranking."""
from __future__ import annotations

from inspect import Parameter, signature
from time import perf_counter

import numpy as np

from reham.contracts import OrientationFreedom
from reham.geometry import rot_z, rotvec_to_mat
from traceplan.contract import EndCandidate

from .trace import JOINT_SLACK

DEFAULT_YAW_OFFSETS_DEG = (0.0, 20.0, -20.0, 40.0, -40.0, 65.0, -65.0, 90.0, -90.0)
DEFAULT_ORBIT_OFFSETS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0)

FALLBACK_HELD_YAW_DEG = (15.0, -15.0, 30.0, -30.0)
FALLBACK_OPEN_YAW_DEG = (20.0, -20.0, 40.0, -40.0)
FALLBACK_OPEN_ORBIT_DEG = (15.0, -15.0)

COMFORTABLE_CLEARANCE_M = 0.02
CLEARANCE_CLAMP_M = (-0.08, 0.08)


def coerce_orientation_freedom(spec) -> OrientationFreedom:
    """Normalize an OrientationFreedom dataclass, mapping dict, or string mode."""
    if spec is None:
        return OrientationFreedom(mode="exact")
    if isinstance(spec, OrientationFreedom):
        return spec
    if isinstance(spec, str):
        return OrientationFreedom(mode=spec)  # type: ignore[arg-type]
    if isinstance(spec, dict):
        return OrientationFreedom(
            mode=spec.get("mode", "exact"),
            yaw_half_range_rad=float(spec.get("yaw_half_range_rad", 0.0)),
            orbit_half_range_rad=float(spec.get("orbit_half_range_rad", 0.0)),
            upright_tilt_tol_rad=float(spec.get("upright_tilt_tol_rad", 0.1745)),
        )
    return OrientationFreedom(
        mode=getattr(spec, "mode", "exact"),
        yaw_half_range_rad=float(getattr(spec, "yaw_half_range_rad", 0.0)),
        orbit_half_range_rad=float(getattr(spec, "orbit_half_range_rad", 0.0)),
        upright_tilt_tol_rad=float(getattr(spec, "upright_tilt_tol_rad", 0.1745)),
    )


def expand_yaw_free(
    R_nom,
    up_site=None,
    yaw_offsets_deg=DEFAULT_YAW_OFFSETS_DEG,
    upright_tilt_tol_rad: float = 0.1745,
) -> list[tuple[np.ndarray, dict]]:
    """Rotate site-frame R_nom around world +Z while verifying optional upright tilt bound."""
    R_base = np.asarray(R_nom, dtype=float)
    u_unit = None
    if up_site is not None:
        u = np.asarray(up_site, dtype=float)
        u_norm = float(np.linalg.norm(u))
        if u_norm > 1e-12:
            u_unit = u / u_norm

    out: list[tuple[np.ndarray, dict]] = []
    tol = float(upright_tilt_tol_rad) + 1e-9
    for dpsi in yaw_offsets_deg:
        deg = float(dpsi)
        R_cand = R_base.copy() if abs(deg) <= 1e-12 else rot_z(float(np.deg2rad(deg))) @ R_base
        if u_unit is not None:
            cos_tilt = float(np.clip((R_cand @ u_unit)[2], -1.0, 1.0))
            if float(np.arccos(cos_tilt)) > tol:
                continue
        out.append((R_cand, {"yaw_deg": deg, "orbit_deg": 0.0}))
    return out


def expand_jaw_orbit(
    R_nom,
    orbit_offsets_deg=DEFAULT_ORBIT_OFFSETS_DEG,
) -> list[tuple[np.ndarray, dict]]:
    """Orbit approach axis around the world jaw-closing axis (+X_site = R_nom[:, 0])."""
    R_base = np.asarray(R_nom, dtype=float)
    jaw_world = np.asarray(R_base[:, 0], dtype=float)
    norm = float(np.linalg.norm(jaw_world))
    jaw_axis = jaw_world / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])

    out: list[tuple[np.ndarray, dict]] = []
    for deg_val in orbit_offsets_deg:
        deg = float(deg_val)
        alpha = float(np.deg2rad(deg))
        R_cand = R_base.copy() if abs(alpha) <= 1e-12 else rotvec_to_mat(alpha * jaw_axis) @ R_base
        out.append((R_cand, {"yaw_deg": 0.0, "orbit_deg": deg}))
    return out


def manifold_candidates_for_freedom(
    R_nom,
    freedom: OrientationFreedom,
    *,
    up_site=None,
) -> list[tuple[np.ndarray, dict]]:
    """Expand a nominal site rotation into manifold orientation candidates for freedom.mode."""
    R_base = np.asarray(R_nom, dtype=float)
    if freedom.mode == "yaw_free":
        offsets = DEFAULT_YAW_OFFSETS_DEG
        if freedom.yaw_half_range_rad > 0.0:
            max_deg = float(np.rad2deg(freedom.yaw_half_range_rad))
            offsets = tuple(d for d in DEFAULT_YAW_OFFSETS_DEG if abs(d) <= max_deg + 1e-6)
            if len(offsets) <= 1 and max_deg > 1e-3:
                offsets = (0.0, max_deg, -max_deg)
        cands = expand_yaw_free(
            R_base,
            up_site=up_site,
            yaw_offsets_deg=offsets,
            upright_tilt_tol_rad=freedom.upright_tilt_tol_rad,
        )
        if not cands:
            return [(R_base.copy(), {"yaw_deg": 0.0, "orbit_deg": 0.0})]
        return cands
    if freedom.mode == "orbit":
        offsets = DEFAULT_ORBIT_OFFSETS_DEG
        if freedom.orbit_half_range_rad > 0.0:
            max_deg = float(np.rad2deg(freedom.orbit_half_range_rad))
            offsets = tuple(d for d in DEFAULT_ORBIT_OFFSETS_DEG if abs(d) <= max_deg + 1e-6)
            if len(offsets) <= 1 and max_deg > 1e-3:
                offsets = (0.0, max_deg, -max_deg)
        return expand_jaw_orbit(R_base, orbit_offsets_deg=offsets)
    return [(R_base.copy(), {"yaw_deg": 0.0, "orbit_deg": 0.0})]


def _accepts_deadline(fn) -> bool:
    try:
        params = signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "deadline" in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values())


def solve_postures(model, R, p, start, finger, deadline=None):
    """Prefer the native nearest safe solution and its most separated alternative."""
    limits = model.limits[:7]
    best = None
    margin = None
    options = {"deadline": deadline} if (deadline is not None and _accepts_deadline(model.solve_ik)) else {}
    for n in (12, 32):
        solutions = model.solve_ik(R, p, start, n_random=n, finger=finger, **options)
        if not len(solutions):
            continue
        solutions = np.atleast_2d(np.asarray(solutions, dtype=float))
        slack = np.minimum(solutions - limits[:, 0], limits[:, 1] - solutions).min(1)
        if margin is None or slack.max() > margin:
            margin, best = float(slack.max()), solutions[int(np.argmax(slack))]
        safe = solutions[slack >= JOINT_SLACK]
        if len(safe):
            seeds = [safe[0]]
            if len(safe) > 1:
                seeds.append(safe[int(np.argmax(np.linalg.norm(safe - safe[0], axis=1)))])
            return seeds, margin, True
    return ([] if best is None else [best]), margin, False


def score_manifold_posture(
    q: np.ndarray,
    q_start: np.ndarray,
    limits: np.ndarray,
    min_clearance_m: float,
    angle_offset_rad: float,
) -> float:
    """Kinematic & geometric objective J(q) for manifold posture selection."""
    q7 = np.asarray(q, dtype=float)[:7]
    q0 = np.asarray(q_start, dtype=float)[:7]
    lim = np.asarray(limits, dtype=float)[:7]
    min_joint_slack = float(np.minimum(q7 - lim[:, 0], lim[:, 1] - q7).min())
    min_clearance_clamped = float(np.clip(min_clearance_m, CLEARANCE_CLAMP_M[0], CLEARANCE_CLAMP_M[1]))
    max_dq = float(np.max(np.abs(q7 - q0)))
    return float(
        1.5 * min_joint_slack
        + 2.0 * min_clearance_clamped
        - 0.15 * max_dq
        - 0.05 * abs(float(angle_offset_rad))
    )


def rank_manifold_postures(
    rm,
    checker,
    candidates,
    p,
    q_start,
    finger: float,
    exclude=(),
    max_ends: int = 8,
    deadline: float | None = None,
    *,
    entity: str | None = None,
    v3_index: int | None = None,
) -> list[EndCandidate]:
    """Solve IK across manifold orientations, rank postures by safety/margin J(q), and emit EndCandidates."""
    p_arr = np.asarray(p, dtype=float)
    q0 = np.asarray(q_start, dtype=float)[:7]
    limits = np.asarray(rm.limits[:7], dtype=float)
    has_clearance = checker is not None and callable(getattr(checker, "clearance", None))
    excl = tuple(exclude) if exclude else ()

    entries: list[dict] = []
    for order_idx, (R_cand, meta) in enumerate(candidates):
        if deadline is not None and perf_counter() >= deadline:
            break
        R_mat = np.asarray(R_cand, dtype=float)
        seeds, _, _ = solve_postures(rm, R_mat, p_arr, q0, finger, deadline=deadline)
        if not seeds:
            continue
        meta_dict = dict(meta or {})
        yaw_deg = float(meta_dict.get("yaw_deg", 0.0))
        orbit_deg = float(meta_dict.get("orbit_deg", 0.0))
        relaxed_deg = float(np.hypot(yaw_deg, orbit_deg))
        angle_rad = float(np.deg2rad(relaxed_deg))
        for seed_idx, seed in enumerate(seeds):
            q_seed = np.asarray(seed, dtype=float)[:7]
            joint_slack = float(np.minimum(q_seed - limits[:, 0], limits[:, 1] - q_seed).min())
            if has_clearance:
                clr = checker.clearance(q_seed[None, :7], exclude=excl, finger=finger, unknown=False)
                min_clr = min((float(v[0]) for v in clr.values()), default=0.05)
            else:
                min_clr = 0.05
            score = score_manifold_posture(q_seed, q0, limits, min_clr, angle_rad)
            is_nominal = relaxed_deg <= 1e-6
            comfortable_nominal = (
                is_nominal
                and joint_slack >= JOINT_SLACK
                and min_clr >= COMFORTABLE_CLEARANCE_M
            )
            entries.append(
                {
                    "R": R_mat,
                    "q": q_seed,
                    "yaw_deg": yaw_deg,
                    "orbit_deg": orbit_deg,
                    "relaxed_deg": relaxed_deg,
                    "joint_slack": joint_slack,
                    "min_clearance": min_clr,
                    "score": score,
                    "comfortable_nominal": comfortable_nominal,
                    "order": (order_idx, seed_idx),
                }
            )

    if not entries:
        return []

    comfortable_nominals = [e for e in entries if e["comfortable_nominal"]]
    if comfortable_nominals:
        lead = max(comfortable_nominals, key=lambda e: (e["score"], -e["order"][1]))
        rest = [e for e in entries if e is not lead]
        rest.sort(
            key=lambda e: (
                e["min_clearance"] >= 0.0,
                e["min_clearance"] >= COMFORTABLE_CLEARANCE_M and e["joint_slack"] >= JOINT_SLACK,
                e["joint_slack"] >= JOINT_SLACK,
                e["score"],
                -e["order"][0],
                -e["order"][1],
            ),
            reverse=True,
        )
        ordered = [lead, *rest]
    else:
        ordered = sorted(
            entries,
            key=lambda e: (
                e["min_clearance"] >= 0.0,
                e["min_clearance"] >= COMFORTABLE_CLEARANCE_M and e["joint_slack"] >= JOINT_SLACK,
                e["joint_slack"] >= JOINT_SLACK,
                e["score"],
                -e["order"][0],
                -e["order"][1],
            ),
            reverse=True,
        )

    cap = max(1, int(max_ends))
    ends: list[EndCandidate] = []
    for item in ordered[:cap]:
        R_mat = item["R"]
        end = EndCandidate(
            R_mat.copy(),
            p_arr.copy(),
            q=item["q"].copy(),
            approach=R_mat[:, 2].copy(),
            standoff=0.0,
            entity=entity,
        )
        if v3_index is not None:
            end.v3_index = v3_index
        end.end_meta = {
            "yaw_deg": item["yaw_deg"],
            "orbit_deg": item["orbit_deg"],
            "relaxed_deg": item["relaxed_deg"],
            "score": round(float(item["score"]), 5),
            "joint_slack_rad": round(float(item["joint_slack"]), 5),
            "min_clearance_m": round(float(item["min_clearance"]), 5),
        }
        ends.append(end)
    return ends
