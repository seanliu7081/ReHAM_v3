"""Unit tests for visual query decoupling, co-moving RGB-D payload extraction, and certified thin-hold slab binding."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.held import HeldObjectPolicy
from reham.execution.motion import Checker
from reham.execution.payload_motion import (
    build_thin_pad_slab_site,
    candidate_grasp_queries,
    extract_comoving_payload_points,
    normalize_grasp_queries,
    snapshot_pre_close_points,
)
from reham.execution.review import ReviewMotion
from reham.geometry import rot_z
from reham.perception.frames import Frame
from reham.world.scene import FREE, ObjectModel, SceneMap


K_CAM = np.array([[240.0, 0.0, 96.0], [0.0, 240.0, 72.0], [0.0, 0.0, 1.0]], dtype=float)
SHAPE_CAM = (144, 192)


def _top_down_frame(name, points_world, *, cam_xyz=(0.0, 0.0, 0.55), table_z=0.0, step=0, rgb_fn=None):
    """Project synthetic 3D surface samples onto a calibrated downward pinhole depth image."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = cam_xyz
    H, W = SHAPE_CAM
    depth = np.full((H, W), float(cam_xyz[2] - table_z), dtype=np.float32)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    frame = Frame(name, rgb, depth, K_CAM.copy(), T, np.zeros((H, W), dtype=bool), step, np.zeros(9, dtype=float))
    pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
    if len(pts):
        uv, z = frame.project(pts)
        cols = np.floor(uv[:, 0]).astype(int)
        rows = np.floor(uv[:, 1]).astype(int)
        ok = (z > 0.02) & (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
        order = np.argsort(-z[ok])
        r_ok, c_ok, z_ok, p_ok = rows[ok][order], cols[ok][order], z[ok][order], pts[ok][order]
        depth[r_ok, c_ok] = z_ok.astype(np.float32)
        if rgb_fn is not None:
            rgb[r_ok, c_ok] = rgb_fn(p_ok)
    return frame


class _TestPolicy(HeldObjectPolicy, ReviewMotion):
    empty_stop_readings = 5
    thin_lift_m = 0.012
    gap_tolerance_m = 0.0008

    @staticmethod
    def _off_stop(gap):
        return 0.0005 < gap <= 0.002

    @staticmethod
    def _at_stop(gap):
        return gap <= 0.0005


def _make_policy(*, opening=0.024, pose_xyz=(0.0, 0.0, 0.04)):
    m = _TestPolicy()
    state = {"R": np.eye(3, dtype=float), "p": np.array(pose_xyz, dtype=float), "gap": float(opening), "steps": 1}
    events = []
    payload_flags = []

    rm = SimpleNamespace(
        points=SimpleNamespace(group=np.array([], dtype=int), radius=np.array([], dtype=float), local=[]),
        site_pose=lambda q: (np.broadcast_to(state["R"], (len(q), 3, 3)), np.broadcast_to(state["p"], (len(q), 3))),
    )
    rb = SimpleNamespace(
        steps=state["steps"],
        grip_cmd=1.0,
        eef_pose=lambda: (state["R"].copy(), state["p"].copy()),
        finger_opening=lambda: state["gap"],
        measured_opening=lambda q, **kw: state["gap"],
        q=lambda: np.r_[state["p"], np.zeros(4), state["gap"] / 2.0, -state["gap"] / 2.0],
        set_payload_attached=lambda flag: payload_flags.append(bool(flag)),
    )
    scene = SceneMap([-0.30, -0.30, 0.0], [0.30, 0.30, 0.45], res=0.01, table_z=0.0, table_xy=(-0.30, 0.30, -0.30, 0.30))
    scene.state.fill(FREE)
    objects = {}
    seg_queries = {}

    def detect(rgb, query):
        fn = seg_queries.get(query)
        return [] if fn is None else fn(rgb)

    h = SimpleNamespace(
        rb=rb,
        rm=rm,
        scene=scene,
        objects=objects,
        id_map={},
        held=None,
        held_width=None,
        visual_table_z=0.0,
        table_z=0.0,
        table_xy=(-0.30, 0.30, -0.30, 0.30),
        workspace=SimpleNamespace(vacated_table_margin_m=0.008),
        gripper_geom={"pad_z": (-0.018, 0.018), "pad_y": 0.012, "pad_inner_open": 0.04},
        seg=SimpleNamespace(detect=detect),
        recent_segment_queries=[],
        _clear_vacated=lambda *a, **kw: None,
        _clear_held_ghost=lambda *a, **kw: None,
        _forget_free=lambda *a, **kw: None,
        log=lambda event, **kw: events.append((event, kw)),
    )
    h.checker = Checker(rm, scene, objects)
    m.rb, m.h = rb, h
    m._init_grasp()
    return m, state, events, seg_queries, payload_flags


def test_query_ordering_and_decoupled_sam_attach_preserves_logical_grasp_name():
    q = normalize_grasp_queries(["spoon"], primary_name="spoon", updated_name="silver spoon handle")
    assert q == ["silver spoon handle", "spoon"]
    q2 = normalize_grasp_queries(q, primary_name="spoon", appearance_query="metallic utensil")
    assert q2 == ["metallic utensil", "silver spoon handle", "spoon"]
    cand = candidate_grasp_queries(q2, recent_queries=["old query", "fresh segment query"])
    assert cand == ["metallic utensil", "silver spoon handle", "spoon", "fresh segment query", "old query"]

    m, state, events, seg_queries, _ = _make_policy(opening=0.018, pose_xyz=(0.0, 0.0, 0.12))
    # Dense 1 mm surface grid slightly offset from the pad seed box (within 5 cm of refs so SAM holding=True
    # accepts it after 1-px mask erosion, while _pad_component sees 0 pad-seeded points).
    xs = np.linspace(0.025, 0.055, 31)
    ys = np.linspace(-0.012, 0.012, 25)
    part_pts = np.array([[x, y, 0.12] for x in xs for y in ys], dtype=float)
    fr = _top_down_frame(
        "wrist",
        part_pts,
        rgb_fn=lambda pts: np.tile(np.array([[0, 230, 0]], dtype=np.uint8), (len(pts), 1)),
    )
    m.frames = (fr,)

    # Initial close binds logical identity "spoon", whose SAM query yields 0 detections.
    m._accept_gripper("close", "spoon", (state["R"].copy(), np.array([0.0, 0.0, 0.04])))
    m.gaps = deque([0.018] * 5, maxlen=5)
    assert m.grasp_name == "spoon"
    assert m.grasp_queries == ["spoon"]

    called_queries = []
    seg_queries["spoon"] = lambda rgb: (called_queries.append("spoon") or [])
    seg_queries["silver spoon handle"] = lambda rgb: (
        called_queries.append("silver spoon handle") or [(rgb[:, :, 1] > 100, 0.95)]
    )

    # Agent updates transit segment name to "silver spoon handle" (or sets _active_appearance_query).
    assert m._attach("silver spoon handle") is True
    assert called_queries[0] == "silver spoon handle"
    assert m.grasp_name == "spoon"
    assert m.h.held in m.h.objects
    # Logical object identity remains "spoon" while visual query list tracks "silver spoon handle" first!
    assert m.h.objects[m.h.held].name == "spoon"
    assert m.grasp_queries[0] == "silver spoon handle"
    assert "spoon" in m.grasp_queries

    # Opening the gripper clears grasp_name, grasp_queries, and pre-close points.
    m._accept_gripper("open", None, (state["R"].copy(), state["p"].copy()))
    assert m.grasp_name is None
    assert m.grasp_queries == []
    assert m._pre_close_points is None


def test_recent_segment_queries_fallback_recovers_dead_initial_grasp_name():
    m, state, _, seg_queries, _ = _make_policy(opening=0.018, pose_xyz=(0.0, 0.0, 0.12))
    xs = np.linspace(0.024, 0.052, 29)
    ys = np.linspace(-0.010, 0.010, 21)
    part_pts = np.array([[x, y, 0.12] for x in xs for y in ys], dtype=float)
    fr = _top_down_frame(
        "wrist",
        part_pts,
        rgb_fn=lambda pts: np.tile(np.array([[0, 0, 240]], dtype=np.uint8), (len(pts), 1)),
    )
    m.frames = (fr,)
    m._accept_gripper("close", "utensil", (state["R"].copy(), np.array([0.0, 0.0, 0.04])))
    m.gaps = deque([0.018] * 5, maxlen=5)
    m.h.recent_segment_queries = ["blue bowl", " shiny metal spoon "]
    seg_queries["utensil"] = lambda rgb: []
    seg_queries["shiny metal spoon"] = lambda rgb: [(rgb[:, :, 2] > 100, 0.91)]

    assert m._attach("utensil") is True
    assert m.h.objects[m.h.held].name == "utensil"
    assert m.grasp_queries[0] == "shiny metal spoon"


def test_extract_comoving_payload_points_isolates_lifted_rotated_part_from_static_clutter():
    R0 = np.eye(3, dtype=float)
    p0 = np.array([0.0, 0.0, 0.035], dtype=float)

    # Part points in grip-site frame (e.g. a spoon bowl extending 6..12 cm from grip site, occluded near pads).
    local_part = np.array(
        [[x, y, -0.005] for x in np.linspace(0.055, 0.115, 13) for y in np.linspace(-0.016, 0.016, 7)],
        dtype=float,
    )
    part_pre = p0 + local_part @ R0.T
    # Static distractor mug sitting 8 cm to the side (does NOT move when gripper lifts).
    static_clutter = np.array(
        [[x, y, z] for x in np.linspace(-0.09, -0.05, 9) for y in np.linspace(0.05, 0.09, 9) for z in (0.03, 0.06, 0.09)],
        dtype=float,
    )
    pre_frame = _top_down_frame("external", np.vstack([part_pre, static_clutter]), table_z=0.0, step=1)
    pre_pts = snapshot_pre_close_points([pre_frame], (R0, p0), table_z=0.0)
    assert len(pre_pts) > 20
    assert np.all(pre_pts[:, 2] > 0.004)

    # Sub-threshold lift (6 mm < 12 mm) must return empty.
    p_tiny = p0 + np.array([0.0, 0.0, 0.006])
    part_tiny = p_tiny + local_part @ R0.T
    tiny_frame = _top_down_frame("external", np.vstack([part_tiny, static_clutter]), table_z=0.0, step=2)
    assert len(extract_comoving_payload_points(pre_pts, (R0, p0), [tiny_frame], (R0, p_tiny), table_z=0.0)) == 0

    # Real lift (+65 mm Z, +15 mm X) + 20 deg wrist rotation: part moves rigidly, static_clutter stays put.
    R1 = rot_z(np.deg2rad(20.0))
    p1 = p0 + np.array([0.015, -0.010, 0.065])
    part_post = p1 + local_part @ R1.T
    post_frame = _top_down_frame("external", np.vstack([part_post, static_clutter]), table_z=0.0, step=3)

    comoving = extract_comoving_payload_points(pre_pts, (R0, p0), [post_frame], (R1, p1), table_z=0.0)
    assert len(comoving) >= 25
    # Every extracted point must lie on the lifted part and nowhere near static_clutter or the tabletop!
    assert np.all(comoving[:, 2] > 0.080)
    dist_to_clutter = np.linalg.norm(comoving[:, None, :] - static_clutter[None, :, :], axis=-1).min()
    assert dist_to_clutter > 0.040


def test_attach_uses_comoving_fallback_when_sam_and_pad_fail_and_respects_obstacle_veto():
    m, state, events, _, _ = _make_policy(opening=0.016, pose_xyz=(0.0, 0.0, 0.035))
    # Distal bowl of a spoon (6..11 cm from grip site): SAM fails (0 masks) and pad seed box is empty (occluded by jaws).
    local_bowl = np.array(
        [[x, y, 0.0] for x in np.linspace(0.060, 0.110, 11) for y in np.linspace(-0.015, 0.015, 7)],
        dtype=float,
    )
    pre_pose = (state["R"].copy(), state["p"].copy())
    m.frames = (_top_down_frame("external", pre_pose[1] + local_bowl, table_z=0.0, step=1),)
    m._accept_gripper("close", "spoon", pre_pose)
    assert m._pre_close_points is not None and len(m._pre_close_points) >= 20

    # Lift by 60 mm.
    state["p"][:] = [0.0, 0.0, 0.095]
    state["steps"] = 10
    m.rb.steps = 10
    m.gaps = deque([0.016] * 5, maxlen=5)
    lifted_bowl = state["p"] + local_bowl
    m.frames = (_top_down_frame("external", lifted_bowl, table_z=0.0, step=10),)

    # Confirm both SAM and pad component are empty before fallback.
    assert len(m._object_points("spoon", state["p"][None], holding=True)) == 0
    assert len(m._pad_component(state["R"], state["p"], state["gap"])) == 0

    # First verify that a known static obstacle touching the co-moving region vetoes attachment.
    obs = ObjectModel(5, "mug", "mug", "obstacle", 0.08)
    obs.set_points(lifted_bowl[:12] + np.array([0.0, 0.0, 0.005]))
    m.h.objects[5] = obs
    assert m._attach("spoon") is False
    assert m.h.held is None

    # Remove the conflicting obstacle: co-moving extraction now cleanly attaches the lifted payload!
    m.h.objects.clear()
    assert m._attach("spoon") is True
    assert m.h.held is not None
    attached_logs = [kw for ev, kw in events if ev == "v3_attached"]
    assert attached_logs and attached_logs[-1]["source"] == "RGBD_comoving"
    assert attached_logs[-1]["object"] == "spoon"
    assert np.all((state["p"] + m.h.checker.attached.pts_site)[:, 2] > 0.006)


def test_certified_thin_hold_binds_conservative_pad_slab_and_uncertified_refuses():
    slab = build_thin_pad_slab_site(0.0016, (-0.018, 0.018))
    assert slab[:, 0].min() == pytest.approx(-0.0008 - 0.003)
    assert slab[:, 0].max() == pytest.approx(0.0008 + 0.003)
    assert slab[:, 1].min() == pytest.approx(-0.014)
    assert slab[:, 1].max() == pytest.approx(0.014)
    assert slab[:, 2].min() == pytest.approx(-0.018)
    assert slab[:, 2].max() == pytest.approx(0.018)

    m, state, events, _, payload_flags = _make_policy(opening=0.0015, pose_xyz=(0.0, 0.0, 0.030))
    # Empty RGB-D (thin dish edge / thin spoon completely occluded between the closed finger pads).
    m.frames = (_top_down_frame("wrist", np.empty((0, 3)), table_z=0.0, step=1),)
    m._accept_gripper("close", "thin_dish", (state["R"].copy(), state["p"].copy()))
    m.gaps = deque([0.0015] * 5, maxlen=5)

    # Before lifting >= thin_lift_m (12 mm), thin hold is NOT certified -> _thin_unmodelled refuses to bind a slab.
    assert m._thin_hold() is False
    assert m._thin_unmodelled("thin_dish", 0, 0) is False
    assert m._attach("thin_dish") is True  # Uncertified <= 2 mm with gap_floor=None leaves hand unbound
    assert m.h.held is None and m.h.checker.attached is None

    # Consecutive off-stop lift across steps 1 -> 2 -> 3 exceeding 12 mm certifies the thin hold.
    for step_id, z_val in ((2, 0.038), (3, 0.046)):
        m.rb.steps = step_id
        state["p"][2] = z_val
        m._thin_run_read(0.0015)

    assert m._thin_run.certified is True
    assert m._attach("thin_dish") is True
    assert m.h.held is not None
    assert m._thin_attached is True
    assert payload_flags and payload_flags[-1] is True

    att = m.h.checker.attached
    assert att is not None
    assert att.pts_site[:, 0].min() == pytest.approx(-0.00075 - 0.003, abs=1e-4)
    assert att.pts_site[:, 0].max() == pytest.approx(0.00075 + 0.003, abs=1e-4)
    assert att.pts_site[:, 1].min() == pytest.approx(-0.014, abs=1e-4)
    assert att.pts_site[:, 1].max() == pytest.approx(0.014, abs=1e-4)
    assert att.pts_site[:, 2].min() == pytest.approx(-0.018, abs=1e-4)
    assert att.pts_site[:, 2].max() == pytest.approx(0.018, abs=1e-4)

    thin_logs = [kw for ev, kw in events if ev == "thin_unmodelled"]
    assert thin_logs and thin_logs[-1]["thin_unmodelled_slab_bound"] is True
    assert thin_logs[-1]["object"] == "thin_dish"

    # Verify slip detection still works: consecutive closed-stop readings detach the thin-slab payload!
    for _ in range(m.empty_stop_readings - 1):
        assert m._gap_event(0.0002) is None
        assert m.h.held is not None
    assert m._gap_event(0.0002) == "grip_lost"
    assert m.h.held is None and m.h.checker.attached is None
