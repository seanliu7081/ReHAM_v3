"""Pure-sensor RGB-D co-moving payload extraction, visual query ordering, and thin-hold slab geometry."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from scipy.spatial import cKDTree

from reham.world.scene import voxel_down

_MIN_LIFT_M = 0.012
_PRED_MATCH_TOL_M = 0.010
_STATIC_MIN_DISP_CAP_M = 0.008
_STATIC_DISP_RATIO = 0.45
_PRE_TABLE_CLEAR_M = 0.004
_POST_TABLE_CLEAR_M = 0.005


def _clean_query(value) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def normalize_grasp_queries(
    existing: Iterable[str] | None,
    *,
    primary_name: str | None = None,
    updated_name: str | None = None,
    appearance_query: str | None = None,
) -> list[str]:
    """Maintain an ordered, deduplicated list of visual SAM queries decoupled from logical identity."""
    queries: list[str] = []
    for item in existing or ():
        cleaned = _clean_query(item)
        if cleaned is not None and cleaned not in queries:
            queries.append(cleaned)

    primary = _clean_query(primary_name)
    updated = _clean_query(updated_name)
    active = _clean_query(appearance_query)

    if primary is not None and primary not in queries:
        queries.append(primary)

    if updated is not None and (updated != primary or updated not in queries):
        queries = [updated, *(q for q in queries if q != updated)]

    if active is not None:
        queries = [active, *(q for q in queries if q != active)]

    return queries


def candidate_grasp_queries(
    grasp_queries: Iterable[str] | None,
    *,
    recent_queries: Iterable[str] | None = None,
) -> list[str]:
    """Return ordered visual queries to try, appending recent segment queries as fallbacks."""
    ordered: list[str] = []
    for item in grasp_queries or ():
        cleaned = _clean_query(item)
        if cleaned is not None and cleaned not in ordered:
            ordered.append(cleaned)
    if recent_queries is not None:
        for item in reversed(list(recent_queries)):
            cleaned = _clean_query(item)
            if cleaned is not None and cleaned not in ordered:
                ordered.append(cleaned)
    return ordered


def _iter_frames(frames) -> list:
    if frames is None:
        return []
    if isinstance(frames, Mapping):
        return list(frames.values())
    return list(frames)


def _non_robot_cloud(frames) -> np.ndarray:
    clouds = []
    for fr in _iter_frames(frames):
        pts, _ = fr.backproject(~fr.robot_mask, 1)
        if len(pts):
            valid = np.isfinite(pts).all(axis=1)
            if valid.any():
                clouds.append(pts[valid])
    if not clouds:
        return np.empty((0, 3), dtype=float)
    return np.concatenate(clouds, axis=0)


def snapshot_pre_close_points(
    frames,
    pre_pose,
    table_z: float | None = None,
    max_radius: float = 0.22,
) -> np.ndarray:
    """Snapshot non-robot 3D points near the grip site at close (`<= max_radius`, above `table_z + 4 mm`)."""
    if pre_pose is None:
        return np.empty((0, 3), dtype=float)
    _, p0 = pre_pose
    p0 = np.asarray(p0, dtype=float).reshape(3)
    if not np.isfinite(p0).all():
        return np.empty((0, 3), dtype=float)
    pts = _non_robot_cloud(frames)
    if not len(pts):
        return np.empty((0, 3), dtype=float)
    keep = np.linalg.norm(pts - p0, axis=1) <= float(max_radius)
    if table_z is not None and np.isfinite(table_z):
        keep &= pts[:, 2] > float(table_z) + _PRE_TABLE_CLEAR_M
    pts = pts[keep]
    if not len(pts):
        return np.empty((0, 3), dtype=float)
    return voxel_down(pts, 0.003)


def extract_comoving_payload_points(
    pre_points,
    pre_pose,
    post_frames,
    post_pose,
    table_z: float | None,
    max_radius: float = 0.22,
) -> np.ndarray:
    """Extract pure-sensor RGB-D points that moved rigidly with the gripper from `pre_pose` to `post_pose`."""
    if pre_points is None or pre_pose is None or post_pose is None or not post_frames:
        return np.empty((0, 3), dtype=float)

    pre_pts = np.asarray(pre_points, dtype=float).reshape(-1, 3)
    pre_pts = pre_pts[np.isfinite(pre_pts).all(axis=1)]
    if not len(pre_pts):
        return np.empty((0, 3), dtype=float)

    R0, p0 = pre_pose
    R1, p1 = post_pose
    R0 = np.asarray(R0, dtype=float).reshape(3, 3)
    p0 = np.asarray(p0, dtype=float).reshape(3)
    R1 = np.asarray(R1, dtype=float).reshape(3, 3)
    p1 = np.asarray(p1, dtype=float).reshape(3)
    if not (np.isfinite(R0).all() and np.isfinite(p0).all() and np.isfinite(R1).all() and np.isfinite(p1).all()):
        return np.empty((0, 3), dtype=float)

    lift_disp = float(np.linalg.norm(p1 - p0))
    if lift_disp < _MIN_LIFT_M:
        return np.empty((0, 3), dtype=float)

    table_finite = float(table_z) if (table_z is not None and np.isfinite(table_z)) else None
    if table_finite is not None:
        pre_above = pre_pts[pre_pts[:, 2] > table_finite + _PRE_TABLE_CLEAR_M]
    else:
        pre_above = pre_pts
    if not len(pre_above):
        return np.empty((0, 3), dtype=float)

    pre_near = pre_above[np.linalg.norm(pre_above - p0, axis=1) <= float(max_radius)]
    if not len(pre_near):
        return np.empty((0, 3), dtype=float)

    P_post = _non_robot_cloud(post_frames)
    if not len(P_post):
        return np.empty((0, 3), dtype=float)

    keep_post = np.linalg.norm(P_post - p1, axis=1) <= float(max_radius)
    if table_finite is not None:
        keep_post &= P_post[:, 2] > table_finite + _POST_TABLE_CLEAR_M
    P_post = P_post[keep_post]
    if not len(P_post):
        return np.empty((0, 3), dtype=float)
    P_post = voxel_down(P_post, 0.003)

    P_pred = p1 + ((pre_near - p0) @ R0) @ R1.T
    d_pred, _ = cKDTree(P_pred).query(P_post, k=1)
    d_static, _ = cKDTree(pre_above).query(P_post, k=1)
    min_static_disp = min(_STATIC_MIN_DISP_CAP_M, _STATIC_DISP_RATIO * lift_disp)

    comoving = P_post[(d_pred <= _PRED_MATCH_TOL_M) & (d_static > min_static_disp)]
    if not len(comoving):
        return np.empty((0, 3), dtype=float)
    return voxel_down(comoving, 0.003)


def build_thin_pad_slab_site(
    opening: float,
    pad_z_bounds: tuple[float, float],
    *,
    x_pad: float = 0.003,
    y_half: float = 0.014,
) -> np.ndarray:
    """Build a conservative thin pad-slab point set in grip-site coordinates between closed jaws."""
    half_x = 0.5 * max(0.0, float(opening)) + float(x_pad)
    zlo, zhi = float(pad_z_bounds[0]), float(pad_z_bounds[1])
    if zhi <= zlo:
        zhi = zlo + 0.008
    xs = np.array([-half_x, 0.0, half_x], dtype=float)
    ys = np.linspace(-float(y_half), float(y_half), 5, dtype=float)
    nz = max(3, int(round((zhi - zlo) / 0.006)) + 1)
    zs = np.linspace(zlo, zhi, nz, dtype=float)
    return np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
