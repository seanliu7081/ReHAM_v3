"""Pure-sensor multi-view RGB-D part surface fusion and occlusion-aware span estimation."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from reham.contracts import PartGeometry
from reham.geometry import quat_wxyz_to_mat
from reham.world.scene import depth_disproves_points, voxel_down

_WINDOW_RADIUS_M = 0.14
_VOXEL_M = 0.003
_CLUSTER_RADIUS_M = 0.012
_SUPPORT_MIN_HEIGHT_M = 0.004
_ANNULUS_INNER_M = 0.02
_ANNULUS_OUTER_M = 0.08


def _box_corners(lo_3d: np.ndarray, hi_3d: np.ndarray) -> np.ndarray:
    xs = (lo_3d[0], hi_3d[0])
    ys = (lo_3d[1], hi_3d[1])
    zs = (lo_3d[2], hi_3d[2])
    return np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)


def _frame_points_in_box(frame, lo_3d: np.ndarray, hi_3d: np.ndarray) -> np.ndarray:
    """Backproject valid non-robot, non-edge depth pixels of `frame` inside `[lo_3d, hi_3d]`."""
    H, W = frame.depth.shape
    if H == 0 or W == 0:
        return np.empty((0, 3), dtype=float)
    R, t = frame.T_wc[:3, :3], frame.T_wc[:3, 3]
    corners = _box_corners(lo_3d, hi_3d)
    pc = (corners - t) @ R
    if np.all(pc[:, 2] <= 0.02):
        return np.empty((0, 3), dtype=float)
    if np.all(pc[:, 2] > 0.02):
        u = frame.K[0, 0] * (pc[:, 0] / pc[:, 2]) + frame.K[0, 2]
        v = frame.K[1, 1] * (pc[:, 1] / pc[:, 2]) + frame.K[1, 2]
        c0 = max(0, int(np.floor(np.min(u))) - 2)
        c1 = min(W, int(np.ceil(np.max(u))) + 3)
        r0 = max(0, int(np.floor(np.min(v))) - 2)
        r1 = min(H, int(np.ceil(np.max(v))) + 3)
        if c0 >= c1 or r0 >= r1:
            return np.empty((0, 3), dtype=float)
    else:
        r0, r1, c0, c1 = 0, H, 0, W

    d = frame.depth[r0:r1, c0:c1]
    sel = np.isfinite(d) & (d > 0.02) & (d < 5.0) & (~frame.robot_mask[r0:r1, c0:c1])
    edge = getattr(frame, "meta", {}).get("edge_mask")
    if edge is not None:
        sel = sel & (~edge[r0:r1, c0:c1])
    if not sel.any():
        return np.empty((0, 3), dtype=float)

    rr, cc = np.nonzero(sel)
    z = d[rr, cc].astype(float)
    c_full = cc + c0
    r_full = rr + r0
    x = (c_full + 0.5 - frame.K[0, 2]) / frame.K[0, 0] * z
    y = (r_full + 0.5 - frame.K[1, 2]) / frame.K[1, 1] * z
    pw = np.column_stack((x, y, z)) @ R.T + t
    in_box = np.all((pw >= lo_3d) & (pw <= hi_3d), axis=1)
    return pw[in_box]


def _estimate_local_support_z(
    seed_xy: np.ndarray,
    seed_top_z: float,
    frame_map: Mapping[str, object],
    table_z_finite: float | None,
) -> float | None:
    """Estimate support plane height from non-robot samples in a 2..8 cm outer XY annulus."""
    xy_lo = seed_xy.min(axis=0) - (_ANNULUS_OUTER_M + 0.005)
    xy_hi = seed_xy.max(axis=0) + (_ANNULUS_OUTER_M + 0.005)
    z_lo = (min(table_z_finite, seed_top_z) - 0.15) if table_z_finite is not None else (seed_top_z - 0.35)
    z_hi = seed_top_z - 0.0035
    if z_hi > z_lo:
        lo_3d = np.array([xy_lo[0], xy_lo[1], z_lo], dtype=float)
        hi_3d = np.array([xy_hi[0], xy_hi[1], z_hi], dtype=float)
        clouds = [_frame_points_in_box(fr, lo_3d, hi_3d) for fr in frame_map.values()]
        clouds = [c for c in clouds if len(c)]
        if clouds:
            cand = np.concatenate(clouds, axis=0)
            d_xy, _ = cKDTree(seed_xy).query(cand[:, :2], k=1)
            annulus = cand[(d_xy >= _ANNULUS_INNER_M) & (d_xy <= _ANNULUS_OUTER_M)]
            annulus = voxel_down(annulus, 0.004)
            if len(annulus) >= 8:
                zs = np.sort(annulus[:, 2])
                band = 0.006
                lo_idx = np.searchsorted(zs, zs - band, side="left")
                hi_idx = np.searchsorted(zs, zs + band, side="right")
                counts = hi_idx - lo_idx
                best_idx = int(np.argmax(counts))
                if counts[best_idx] >= 8:
                    z_mode = float(zs[best_idx])
                    inliers = zs[(zs >= z_mode - band) & (zs <= z_mode + band)]
                    return float(np.median(inliers))
    return table_z_finite


def _axis_is_occluded(
    cluster_pts: np.ndarray,
    center_xy: np.ndarray,
    u: np.ndarray,
    u_orth: np.ndarray,
    z_probe: float,
    frame_map: Mapping[str, object],
    per_view_cluster: Mapping[str, np.ndarray],
) -> bool:
    """Return True when either opposing face along horizontal unit axis `u` lies in ray shadow."""
    s = (cluster_pts[:, :2] - center_xy) @ u
    s_lo, s_hi = float(np.min(s)), float(np.max(s))
    span = s_hi - s_lo
    if span < 0.002 or s_lo >= -1e-4 or s_hi <= 1e-4:
        return True

    t = (cluster_pts[:, :2] - center_xy) @ u_orth
    t_q25, t_med, t_q75 = np.percentile(t, [25.0, 50.0, 75.0])

    for sign in (-1.0, 1.0):
        side_observed = False
        for v_name, pts_v in per_view_cluster.items():
            fr = frame_map.get(v_name)
            if fr is None:
                continue
            cam_xy = fr.T_wc[:2, 3]
            cam_proj = float((cam_xy - center_xy) @ u)
            pts_proj = (pts_v[:, :2] - center_xy) @ u
            if sign * cam_proj > max(0.03, 0.5 * span) and np.any(sign * pts_proj > 0.001):
                side_observed = True
                break

        if not side_observed:
            s_edge = s_hi if sign > 0 else s_lo
            for delta in (0.008, 0.014, 0.020):
                s_probe = s_edge + sign * delta
                probes = np.array(
                    [np.r_[center_xy + s_probe * u + tv * u_orth, z_probe] for tv in (t_q25, t_med, t_q75)],
                    dtype=float,
                )
                for fr in frame_map.values():
                    if depth_disproves_points(fr, probes, 0.006, occlusion_mask=fr.robot_mask).any():
                        side_observed = True
                        break
                if side_observed:
                    break

        if not side_observed:
            return True

    return False


def _recommended_down_yaw_deg(u_minor: np.ndarray, down0_wxyz=None, hand_to_site=None) -> float:
    """Compute `down<Yaw>` degrees in (-90, 90] aligning jaw opening axis (site +X) with `u_minor`."""
    yaw0 = 0.0
    if down0_wxyz is not None:
        q0 = np.asarray(down0_wxyz, dtype=float).reshape(4)
        if np.isfinite(q0).all() and np.linalg.norm(q0) > 1e-8:
            H = np.eye(3) if hand_to_site is None else np.asarray(hand_to_site, dtype=float).reshape(3, 3)
            R_site0 = quat_wxyz_to_mat(q0 / np.linalg.norm(q0)) @ H
            jaw0_xy = R_site0[:2, 0]
            if np.linalg.norm(jaw0_xy) > 1e-8:
                yaw0 = float(np.arctan2(jaw0_xy[1], jaw0_xy[0]))

    minor_yaw = float(np.arctan2(u_minor[1], u_minor[0]))
    delta_rad = (minor_yaw - yaw0 + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    if delta_rad <= -0.5 * np.pi + 1e-12:
        delta_rad += np.pi
    deg = round(float(np.degrees(delta_rad)), 1) + 0.0
    if deg <= -90.0:
        deg += 180.0
    return deg + 0.0


def compute_multiview_part_geometry(
    seed_points,
    primary_view: str,
    frames: Mapping[str, object] | Iterable[object],
    table_z: float | None,
    down0_wxyz=None,
    hand_to_site=None,
) -> PartGeometry | None:
    """Fuse calibrated multi-view RGB-D points around `seed_points` into a pure-sensor `PartGeometry`."""
    if seed_points is None:
        return None
    seed_arr = np.asarray(seed_points, dtype=float).reshape(-1, 3)
    seed_arr = seed_arr[np.isfinite(seed_arr).all(axis=1)]
    if len(seed_arr) == 0:
        return None

    frame_map = dict(frames) if isinstance(frames, Mapping) else {f.name: f for f in frames}
    if not frame_map:
        return None

    table_z_finite = float(table_z) if (table_z is not None and np.isfinite(table_z)) else None
    if table_z_finite is not None:
        above = seed_arr[seed_arr[:, 2] > table_z_finite + _SUPPORT_MIN_HEIGHT_M]
        if len(above) == 0:
            return None
        core_seed = above
    else:
        core_seed = seed_arr

    seed_ds = voxel_down(core_seed, _VOXEL_M)
    if len(seed_ds) > 4000:
        seed_ds = seed_ds[np.linspace(0, len(seed_ds) - 1, 4000, dtype=int)]

    seed_top_z = float(np.percentile(seed_ds[:, 2], 95))
    local_support_z = _estimate_local_support_z(seed_ds[:, :2], seed_top_z, frame_map, table_z_finite)

    if local_support_z is not None:
        seed_valid = seed_ds[seed_ds[:, 2] > local_support_z + _SUPPORT_MIN_HEIGHT_M]
    else:
        seed_valid = seed_ds
    if len(seed_valid) == 0:
        return None

    lo_3d = seed_valid.min(axis=0) - _WINDOW_RADIUS_M
    hi_3d = seed_valid.max(axis=0) + _WINDOW_RADIUS_M
    if local_support_z is not None:
        lo_3d[2] = max(lo_3d[2], local_support_z + _SUPPORT_MIN_HEIGHT_M)

    seed_tree = cKDTree(seed_valid)
    per_view_raw: dict[str, np.ndarray] = {}
    for v_name, fr in frame_map.items():
        pts_v = _frame_points_in_box(fr, lo_3d, hi_3d)
        if local_support_z is not None and len(pts_v):
            pts_v = pts_v[pts_v[:, 2] > local_support_z + _SUPPORT_MIN_HEIGHT_M]
        if len(pts_v):
            d_seed, _ = seed_tree.query(pts_v, k=1)
            pts_v = pts_v[d_seed <= _WINDOW_RADIUS_M]
        if v_name == primary_view:
            pts_v = np.concatenate([seed_valid, pts_v], axis=0) if len(pts_v) else seed_valid
        if len(pts_v):
            per_view_raw[v_name] = voxel_down(pts_v, _VOXEL_M)

    if primary_view not in per_view_raw:
        per_view_raw[primary_view] = seed_valid

    union_pts = voxel_down(np.concatenate(list(per_view_raw.values()), axis=0), _VOXEL_M)
    if len(union_pts) < 3:
        return None

    u_tree = cKDTree(union_pts)
    graph = u_tree.sparse_distance_matrix(u_tree, _CLUSTER_RADIUS_M, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    d_u, idx_u = u_tree.query(seed_valid, k=1)
    matched = d_u <= _CLUSTER_RADIUS_M
    if not matched.any():
        return None

    keep_label = int(np.bincount(labels[idx_u[matched]]).argmax())
    cluster_pts = union_pts[labels == keep_label]
    if len(cluster_pts) < 3:
        return None

    c_tree = cKDTree(cluster_pts)
    views_fused: list[str] = []
    per_view_cluster: dict[str, np.ndarray] = {}
    for v_name in frame_map:
        pts_v = per_view_raw.get(v_name)
        if pts_v is not None and len(pts_v):
            in_c = pts_v[c_tree.query(pts_v, k=1)[0] <= 0.0045]
            if len(in_c):
                views_fused.append(v_name)
                per_view_cluster[v_name] = in_c
    if primary_view not in per_view_cluster:
        in_c = seed_valid[c_tree.query(seed_valid, k=1)[0] <= 0.0045]
        if len(in_c):
            views_fused.insert(0, primary_view)
            per_view_cluster[primary_view] = in_c

    xy_centered = cluster_pts[:, :2] - cluster_pts[:, :2].mean(axis=0)
    _, axes = np.linalg.eigh(xy_centered.T @ xy_centered)
    extents = np.ptp(xy_centered @ axes, axis=0)
    major_idx = 1 if extents[1] >= extents[0] else 0
    u_major = axes[:, major_idx].astype(float)
    yaw = float(np.arctan2(u_major[1], u_major[0]))
    if yaw > 0.5 * np.pi:
        yaw -= np.pi
        u_major = -u_major
    elif yaw <= -0.5 * np.pi:
        yaw += np.pi
        u_major = -u_major
    u_minor = np.array([-u_major[1], u_major[0]], dtype=float)

    major_span = float(extents[major_idx])
    minor_span = float(extents[1 - major_idx])
    top_z_m = float(np.percentile(cluster_pts[:, 2], 95))
    height_above_support = (
        None if local_support_z is None else float(max(0.0, top_z_m - local_support_z))
    )

    center_xy = np.median(cluster_pts[:, :2], axis=0)
    z_low = (
        local_support_z + _SUPPORT_MIN_HEIGHT_M
        if local_support_z is not None
        else float(np.percentile(cluster_pts[:, 2], 10))
    )
    z_probe = 0.5 * (min(z_low, top_z_m) + top_z_m)

    major_occluded = _axis_is_occluded(
        cluster_pts, center_xy, u_major, u_minor, z_probe, frame_map, per_view_cluster
    )
    minor_occluded = _axis_is_occluded(
        cluster_pts, center_xy, u_minor, u_major, z_probe, frame_map, per_view_cluster
    )
    jaw_width = float(minor_span) if not minor_occluded else None
    down_yaw_deg = _recommended_down_yaw_deg(u_minor, down0_wxyz=down0_wxyz, hand_to_site=hand_to_site)

    return PartGeometry(
        views_fused=tuple(views_fused),
        sample_count=int(len(cluster_pts)),
        principal_yaw_rad=float(yaw),
        recommended_jaw_down_yaw_deg=float(down_yaw_deg),
        observed_spans_m=(major_span, minor_span),
        jaw_graspable_width_m=jaw_width,
        top_z_m=top_z_m,
        local_support_z_m=local_support_z,
        height_above_support_m=height_above_support,
        shadow_occluded_axes=(bool(major_occluded), bool(minor_occluded)),
    )
