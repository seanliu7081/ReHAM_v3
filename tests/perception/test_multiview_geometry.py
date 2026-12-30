"""Unit tests for pure-sensor multi-view RGB-D part geometry and measurement attachment."""
from __future__ import annotations

import numpy as np
import pytest

from reham.agent.protocol import _public
from reham.geometry import mat_to_quat_wxyz, quat_wxyz_to_mat, rot_z, top_down_rotation
from reham.perception.frames import Frame
from reham.perception.measurement import measure, measure_and_register
from reham.perception.multiview_geometry import compute_multiview_part_geometry


K_TEST = np.array([[260.0, 0.0, 160.0], [0.0, 260.0, 120.0], [0.0, 0.0, 1.0]], dtype=float)
IMG_SHAPE = (240, 320)


def _look_at_pose(cam_xyz, target_xyz=(0.0, 0.0, 0.04)):
    """Build OpenCV camera->world transform `T_wc` (+Z forward, +X right, +Y down)."""
    cam = np.asarray(cam_xyz, dtype=float)
    target = np.asarray(target_xyz, dtype=float)
    forward = target - cam
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(np.dot(forward, world_up)) > 0.99:
        right = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    T = np.eye(4, dtype=float)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = forward
    T[:3, 3] = cam
    return T


def _camera_rays(T_wc, K=K_TEST, shape=IMG_SHAPE):
    H, W = shape
    rows, cols = np.mgrid[0:H, 0:W]
    rc_cam = np.stack(
        [(cols + 0.5 - K[0, 2]) / K[0, 0], (rows + 0.5 - K[1, 2]) / K[1, 1], np.ones((H, W))],
        axis=-1,
    )
    dirs_w = rc_cam @ T_wc[:3, :3].T
    origin_w = T_wc[:3, 3]
    return origin_w, dirs_w


def _ray_obb_depth(origin_w, dirs_w, center_xyz, half_extents, yaw_rad):
    """Exact ray intersection z-depth (along camera optical axis, since rc_cam[...,2]==1) with a yawed 3D box."""
    c, s = np.cos(-yaw_rad), np.sin(-yaw_rad)
    R_inv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ro = (origin_w - np.asarray(center_xyz, dtype=float)) @ R_inv.T
    rd = dirs_w @ R_inv.T
    half = np.asarray(half_extents, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - ro) / rd
        t2 = (half - ro) / rd
    tmin = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
    tmax = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.02)) & np.isfinite(tmin)
    return np.where(hit, np.where(tmin > 0.02, tmin, tmax), np.inf)


def _ray_cylinder_depth(origin_w, dirs_w, center_xy, radius, z_lo, z_hi):
    """Exact ray intersection z-depth with a solid vertical cylinder."""
    ox, oy, oz = origin_w[0] - center_xy[0], origin_w[1] - center_xy[1], origin_w[2]
    dx, dy, dz = dirs_w[..., 0], dirs_w[..., 1], dirs_w[..., 2]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius * radius
    disc = b * b - 4.0 * a * c
    depth = np.full(dx.shape, np.inf, dtype=float)

    valid = (a > 1e-12) & (disc >= 0.0)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_side = (-b - sqrt_disc) / (2.0 * a)
    z_hit = oz + t_side * dz
    hit_side = valid & (t_side > 0.02) & (z_hit >= z_lo) & (z_hit <= z_hi)
    depth = np.where(hit_side, np.minimum(depth, t_side), depth)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_top = (z_hi - oz) / dz
    x_top = ox + t_top * dx
    y_top = oy + t_top * dy
    hit_top = (np.abs(dz) > 1e-9) & (t_top > 0.02) & (x_top * x_top + y_top * y_top <= radius * radius)
    depth = np.where(hit_top, np.minimum(depth, t_top), depth)
    return depth


def _render_scene_frame(name, T_wc, *, boxes=(), cylinders=(), table_z=0.0, step=0):
    origin_w, dirs_w = _camera_rays(T_wc)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - origin_w[2]) / dirs_w[..., 2]
    depth = np.where((dirs_w[..., 2] < -1e-6) & (t_table > 0.02), t_table, np.inf)
    obj_mask = np.zeros(IMG_SHAPE, dtype=bool)
    for center_xyz, half_extents, yaw_rad, mark in boxes:
        d_box = _ray_obb_depth(origin_w, dirs_w, center_xyz, half_extents, yaw_rad)
        closer = d_box < depth
        depth = np.where(closer, d_box, depth)
        if mark:
            obj_mask = np.where(closer, True, obj_mask)
    for center_xy, radius, z_lo, z_hi, mark in cylinders:
        d_cyl = _ray_cylinder_depth(origin_w, dirs_w, center_xy, radius, z_lo, z_hi)
        closer = d_cyl < depth
        depth = np.where(closer, d_cyl, depth)
        if mark:
            obj_mask = np.where(closer, True, obj_mask)
    rgb = np.zeros((*IMG_SHAPE, 3), dtype=np.uint8)
    rgb[obj_mask, 0] = 220
    frame = Frame(
        name=name,
        rgb=rgb,
        depth=depth.astype(np.float32),
        K=K_TEST.copy(),
        T_wc=T_wc.copy(),
        robot_mask=np.zeros(IMG_SHAPE, dtype=bool),
        step=step,
        q=np.zeros(9, dtype=float),
    )
    return frame, obj_mask


def test_three_view_fused_box_geometry_and_calibrated_down_yaw():
    yaw = np.deg2rad(30.0)
    boxes = [((0.02, -0.01, 0.03), (0.055, 0.022, 0.030), yaw, True)]
    f_left, mask_left = _render_scene_frame("external_left", _look_at_pose((-0.38, -0.32, 0.34)), boxes=boxes)
    f_right, _ = _render_scene_frame("external_right", _look_at_pose((-0.32, 0.38, 0.34)), boxes=boxes)
    f_wrist, _ = _render_scene_frame("wrist", _look_at_pose((0.18, 0.02, 0.42)), boxes=boxes)
    frames = {"external_left": f_left, "external_right": f_right, "wrist": f_wrist}

    seed_pts, _ = f_left.backproject(mask_left)
    geom = compute_multiview_part_geometry(seed_pts, "external_left", frames, table_z=0.0)
    assert geom is not None
    assert geom.views_fused == ("external_left", "external_right", "wrist")
    assert geom.sample_count >= 150
    assert geom.principal_yaw_rad == pytest.approx(yaw, abs=0.04)
    assert geom.observed_spans_m[0] == pytest.approx(0.110, abs=0.008)
    assert geom.observed_spans_m[1] == pytest.approx(0.044, abs=0.008)
    assert geom.shadow_occluded_axes == (False, False)
    assert geom.jaw_graspable_width_m == pytest.approx(geom.observed_spans_m[1], abs=1e-6)
    assert geom.local_support_z_m == pytest.approx(0.0, abs=0.004)
    assert geom.top_z_m == pytest.approx(0.060, abs=0.005)
    assert geom.height_above_support_m == pytest.approx(0.060, abs=0.005)
    assert geom.recommended_jaw_down_yaw_deg == pytest.approx(-60.0, abs=2.5)

    # Verify non-trivial down0_wxyz + hand_to_site calibration aligns jaw opening axis across minor span.
    hand_to_site = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
    site0 = top_down_rotation(np.deg2rad(20.0))
    down0_wxyz = mat_to_quat_wxyz(site0 @ hand_to_site.T)
    geom_cal = compute_multiview_part_geometry(
        seed_pts, "external_left", frames, table_z=0.0, down0_wxyz=down0_wxyz, hand_to_site=hand_to_site
    )
    assert geom_cal is not None
    R_site_rec = rot_z(np.deg2rad(geom_cal.recommended_jaw_down_yaw_deg)) @ quat_wxyz_to_mat(down0_wxyz) @ hand_to_site
    jaw_axis_xy = R_site_rec[:2, 0]
    major_axis_xy = np.array([np.cos(geom_cal.principal_yaw_rad), np.sin(geom_cal.principal_yaw_rad)])
    assert abs(float(np.dot(jaw_axis_xy, major_axis_xy))) < 0.05


def test_single_side_view_self_occlusion_withholds_graspable_width_until_opposed():
    # Hollow/open-top cylinder proxy: only the vertical side wall of an 80 mm diameter mug is observed
    # from a low side camera at (-0.48, 0.0, 0.09), so the +X back half lies in ray shadow.
    cyl = [((0.0, 0.0), 0.040, 0.0, 0.14, True)]
    f_front, mask_front = _render_scene_frame("front", _look_at_pose((-0.48, 0.0, 0.09), (0.0, 0.0, 0.07)), cylinders=cyl)
    seed_front, _ = f_front.backproject(mask_front)
    # Keep points below the flat cap so only the front cylindrical arc is observed.
    seed_front = seed_front[seed_front[:, 2] < 0.13]
    f_front.depth[f_front.backproject()[1][:, 0], f_front.backproject()[1][:, 1]] = f_front.depth[
        f_front.backproject()[1][:, 0], f_front.backproject()[1][:, 1]
    ]

    single = compute_multiview_part_geometry(seed_front, "front", {"front": f_front}, table_z=0.0)
    assert single is not None
    assert single.views_fused == ("front",)
    # Lateral Y width (~80 mm) is bracketed, while line-of-sight X depth (< 45 mm front arc) is shadow-occluded!
    assert single.observed_spans_m[1] < 0.050
    assert single.shadow_occluded_axes == (False, True)
    assert single.jaw_graspable_width_m is None

    # Adding an opposing rear camera completes the 80 mm cylinder and unlocks jaw_graspable_width_m.
    f_back, _ = _render_scene_frame("back", _look_at_pose((0.48, 0.0, 0.22), (0.0, 0.0, 0.07)), cylinders=cyl)
    f_top, _ = _render_scene_frame("wrist", _look_at_pose((0.0, 0.02, 0.48), (0.0, 0.0, 0.07)), cylinders=cyl)
    fused = compute_multiview_part_geometry(
        seed_front, "front", {"front": f_front, "back": f_back, "wrist": f_top}, table_z=0.0
    )
    assert fused is not None
    assert set(fused.views_fused) == {"front", "back", "wrist"}
    assert fused.shadow_occluded_axes == (False, False)
    assert fused.jaw_graspable_width_m == pytest.approx(0.080, abs=0.008)


def test_annulus_local_support_z_on_elevated_tray_and_table_fallback():
    # Raised tray (24 cm x 24 cm, top at z = 0.050 m) with a small part sitting on top (top at z = 0.086 m).
    boxes = [
        ((0.0, 0.0, 0.025), (0.12, 0.12, 0.025), 0.0, False),
        ((0.0, 0.0, 0.068), (0.035, 0.015, 0.018), 0.0, True),
    ]
    f_top, part_mask = _render_scene_frame("wrist", _look_at_pose((0.0, -0.05, 0.48), (0.0, 0.0, 0.06)), boxes=boxes)
    seed_pts, _ = f_top.backproject(part_mask)

    geom = compute_multiview_part_geometry(seed_pts, "wrist", {"wrist": f_top}, table_z=0.0)
    assert geom is not None
    assert geom.local_support_z_m == pytest.approx(0.050, abs=0.004)
    assert geom.top_z_m == pytest.approx(0.086, abs=0.004)
    assert geom.height_above_support_m == pytest.approx(0.036, abs=0.005)

    # Mask out everything outside the part so the 2..8 cm annulus has no samples -> falls back to table_z.
    f_masked = Frame(
        name="wrist",
        rgb=f_top.rgb,
        depth=f_top.depth.copy(),
        K=f_top.K,
        T_wc=f_top.T_wc,
        robot_mask=~part_mask,
        step=0,
        q=f_top.q,
    )
    fallback = compute_multiview_part_geometry(seed_pts, "wrist", {"wrist": f_masked}, table_z=0.015)
    assert fallback is not None
    assert fallback.local_support_z_m == pytest.approx(0.015, abs=1e-6)
    assert fallback.height_above_support_m == pytest.approx(fallback.top_z_m - 0.015, abs=1e-6)


def test_connected_component_excludes_nearby_distractor_and_masked_pixels():
    # Target bar at y = 0.00 and a separate distractor block at y = 0.065 (gap = 25 mm > 12 mm cluster radius,
    # well inside the 0.14 m bounding window).
    boxes = [
        ((0.0, 0.0, 0.020), (0.045, 0.015, 0.020), 0.0, True),
        ((0.0, 0.065, 0.030), (0.045, 0.025, 0.030), 0.0, False),
    ]
    f1, target_mask = _render_scene_frame("external_left", _look_at_pose((-0.20, -0.20, 0.45)), boxes=boxes)
    f2, _ = _render_scene_frame("external_right", _look_at_pose((0.20, 0.20, 0.45)), boxes=boxes)

    # Add synthetic corrupted depth bridge covered by robot_mask / edge_mask; both must be ignored.
    edge_mask = np.zeros(IMG_SHAPE, dtype=bool)
    f2.meta["edge_mask"] = edge_mask

    seed_pts, _ = f1.backproject(target_mask)
    geom = compute_multiview_part_geometry(seed_pts, "external_left", {"external_left": f1, "external_right": f2}, 0.0)
    assert geom is not None
    assert geom.observed_spans_m[0] == pytest.approx(0.090, abs=0.008)
    assert geom.observed_spans_m[1] == pytest.approx(0.030, abs=0.006)
    assert geom.top_z_m == pytest.approx(0.040, abs=0.004)  # Distractor top (0.060 m) excluded!


class _RedChannelSegmenter:
    def detect(self, rgb, query):
        mask = rgb[:, :, 0] > 100
        return [(mask, 0.92)] if mask.any() else []


def test_measurement_attaches_rounded_multiview_geometry_on_point_surface_and_segment():
    boxes = [((0.0, 0.0, 0.025), (0.050, 0.020, 0.025), 0.25, True)]
    f_left, mask_left = _render_scene_frame("external_left", _look_at_pose((-0.25, -0.25, 0.45)), boxes=boxes, step=3)
    f_right, _ = _render_scene_frame("external_right", _look_at_pose((0.25, 0.25, 0.45)), boxes=boxes, step=3)
    frames = {"external_left": f_left, "external_right": f_right}

    uv, _ = f_left.project(np.array([[0.0, 0.0, 0.050]]))
    px = [int(np.floor(uv[0, 0])), int(np.floor(uv[0, 1]))]
    rows, cols = np.nonzero(mask_left)
    box = [int(cols.min()), int(rows.min()), int(cols.max() + 1), int(rows.max() + 1)]

    requests = [
        {"id": "pt", "kind": "point", "view": "external_left", "pixel": px, "region": None, "query": None, "frame_id": 3},
        {"id": "sf", "kind": "surface", "view": "external_left", "pixel": None, "region": box, "query": "bar", "frame_id": 3},
        {"id": "sg", "kind": "segment", "view": "external_left", "pixel": None, "region": None, "query": "bar", "frame_id": 3},
    ]
    out = measure(frames, requests, 3, _RedChannelSegmenter(), table_z=0.0)
    assert out["status"] == "ok"
    for res in out["results"]:
        assert res["status"] == "ok"
        mv = res["multiview_geometry"]
        assert mv["sensor_only_no_gt"] is True
        assert mv["views_fused"] == ["external_left", "external_right"]
        assert mv["observed_spans_m"][0] == pytest.approx(0.100, abs=0.008)
        assert mv["observed_spans_m"][1] == pytest.approx(0.040, abs=0.008)
        assert mv["jaw_graspable_width_m"] == pytest.approx(mv["observed_spans_m"][1], abs=1e-4)
        for val in (*mv["observed_spans_m"], mv["principal_yaw_rad"], mv["top_z_m"]):
            assert round(val, 4) == val

    # Verify public wire sanitizer accepts multiview_geometry and measure_and_register keeps rounding.
    public = _public({"tool_results": [out]})
    assert public["tool_results"][0]["results"][2]["multiview_geometry"]["sensor_only_no_gt"] is True

    anchors = {}
    reg = measure_and_register(frames, [requests[0]], 3, _RedChannelSegmenter(), anchors, table_z=0.0)
    assert "pt" in anchors
    mv_reg = reg["results"][0]["multiview_geometry"]
    assert round(mv_reg["principal_yaw_rad"], 4) == mv_reg["principal_yaw_rad"]

    # Clicking directly on the flat tabletop (z = 0.0) must not hallucinate a multiview part.
    uv_table, _ = f_left.project(np.array([[0.12, -0.10, 0.0]]))
    px_table = [int(np.floor(uv_table[0, 0])), int(np.floor(uv_table[0, 1]))]
    table_req = [
        {"id": "tbl", "kind": "point", "view": "external_left", "pixel": px_table, "region": None, "query": None, "frame_id": 3}
    ]
    table_out = measure(frames, table_req, 3, None, table_z=0.0)["results"][0]
    assert table_out["status"] == "ok"
    assert table_out["local_geometry"] is None
    assert "multiview_geometry" not in table_out
