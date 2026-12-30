"""Unit tests for ReHAM v3 orientation freedom DSL, seg= query suffix, and prompt instructions."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.actions import ProtocolRepairError, compile_batch, compile_dsl
from reham.agent.wire import INSTRUCTIONS, harness_schema, protocol_hash
from reham.contracts import OrientationFreedom
from reham.execution.batch import ActionBatch
from reham.execution.control import execute_group
from reham.execution.engine import suspend
from reham.geometry import quat_wxyz_to_mat, rot_z


def _packet(*ops, meas=(), s="exec", boxes=None):
    return dict(s=s, why="receding-horizon test", meas=list(meas), ops=list(ops), boxes=boxes)


def test_top_level_schema_and_receding_horizon_prompt():
    schema = harness_schema()
    assert set(schema["properties"]) == {"s", "why", "meas", "ops", "boxes"}
    assert "calc" not in schema["properties"]
    assert "agent_rule" not in schema["properties"]
    assert len(protocol_hash()) == 64

    # Pure API & hardware spec contains zero strategy prescriptions or oblique rim bias recipes.
    assert "Queue the whole transfer when source and destination are clear" not in INSTRUCTIONS
    assert "A physical check can continue into a queued transit" not in INSTRUCTIONS
    assert "45-deg oblique rim grasp" not in INSTRUCTIONS
    assert "3-view RGB review" in INSTRUCTIONS

    for required_term in (
        "multiview_geometry",
        "recommended_jaw_down_yaw_deg",
        "observed_spans_m",
        "jaw_graspable_width_m",
        "height_above_support_m",
        "yaw_free",
        "downYaw:yaw_free",
        "downYaw:orbit",
        "seg=query",
        "heavy_end_dir_world",
    ):
        assert required_term in INSTRUCTIONS, required_term


def test_existing_rotation_tokens_remain_backward_compatible():
    down0 = (0.0, 1.0, 0.0, 0.0)
    raw = _packet(
        "T 0.2,0.0,0.3",
        "T 0.2,0.0,0.3 keep",
        "T 0.2,0.0,0.3 down90",
        "T 0.2,0.0,0.3 q=0,1,0,0",
        "C d 0,0,0.04 down30",
    )
    answer, batch = compile_batch(raw, frame_id=2, views={}, down0_hand_wxyz=down0)
    modes = [seg.candidates[0].target.orientation_freedom.mode for seg in batch.actions]
    assert modes == ["keep", "keep", "down", "exact", "down"]
    for seg in batch.actions:
        cand = seg.candidates[0]
        assert isinstance(cand.target.orientation_freedom, OrientationFreedom)
        assert "orientation_freedom" not in cand.pending()
        assert "orientation_freedom" not in cand.command()
    # Ensure wire contract and suspended slice are 100% JSON-serializable.
    json.dumps(answer, allow_nan=False)
    json.dumps(suspend(batch.actions), allow_nan=False)


def test_transit_yaw_free_and_orbit_tokens_parse_and_roundtrip():
    down0 = (0.0, 1.0, 0.0, 0.0)
    anchors = {"p": {"frame_id": 1, "xyz_m": [0.3, -0.1, 0.12]}}
    raw = _packet(
        "T 0.35,-0.10,0.28 yaw_free | T 0.35,-0.10,0.28 down90:yaw_free | T 0.35,-0.10,0.28 q=0,0.7071,0.7071,0:yaw_free obj=mug",
        "T @p+0,0,0.06 down45:orbit | T 0.30,-0.10,0.18 q=0,1,0,0:orbit obj=mug @obs",
    )
    answer, batch = compile_batch(raw, frame_id=3, views={}, active_anchors=anchors, down0_hand_wxyz=down0)

    # First segment: yaw_free variants
    c0, c1, c2 = batch.actions[0].candidates
    assert c0.target.orientation_freedom == OrientationFreedom(
        mode="yaw_free", yaw_half_range_rad=math.pi / 2
    )
    assert c0.target.hand_wxyz == pytest.approx(down0)
    assert not c0.directional

    assert c1.target.orientation_freedom == OrientationFreedom(
        mode="yaw_free", yaw_half_range_rad=math.pi / 2
    )
    np.testing.assert_allclose(
        quat_wxyz_to_mat(c1.target.hand_wxyz),
        rot_z(math.pi / 2) @ quat_wxyz_to_mat(down0),
        atol=1e-12,
    )
    assert c1.directional

    assert c2.target.orientation_freedom == OrientationFreedom(
        mode="yaw_free", yaw_half_range_rad=math.pi / 2
    )
    assert math.isclose(math.hypot(*c2.target.hand_wxyz), 1.0, rel_tol=1e-9)

    # Second segment: orbit variants
    o0, o1 = batch.actions[1].candidates
    assert o0.target.orientation_freedom == OrientationFreedom(
        mode="orbit", orbit_half_range_rad=math.radians(35.0)
    )
    np.testing.assert_allclose(
        quat_wxyz_to_mat(o0.target.hand_wxyz),
        rot_z(math.pi / 4) @ quat_wxyz_to_mat(down0),
        atol=1e-12,
    )
    assert o1.target.orientation_freedom == OrientationFreedom(
        mode="orbit", orbit_half_range_rad=math.radians(35.0)
    )
    assert o1.target.hand_wxyz == pytest.approx(down0)

    # Both pending() and command() carry JSON-serializable orientation_freedom supporting key & attr access.
    for cand, expected_mode in ((c0, "yaw_free"), (c1, "yaw_free"), (o0, "orbit"), (o1, "orbit")):
        for view in (cand.pending(), cand.command()):
            freedom = view["orientation_freedom"]
            assert isinstance(freedom, dict)
            assert freedom["mode"] == expected_mode
            assert freedom.mode == expected_mode

    # Full JSON round-trip through compile_dsl -> json.dumps -> json.loads -> ActionBatch.parse
    encoded = json.dumps(answer, allow_nan=False)
    reparsed = ActionBatch.parse(json.loads(encoded), 3)
    assert reparsed.actions[0].candidates[0].target.orientation_freedom == c0.target.orientation_freedom
    assert reparsed.actions[1].candidates[0].target.orientation_freedom == o0.target.orientation_freedom
    json.dumps(suspend(batch.actions), allow_nan=False)


@pytest.mark.parametrize(
    "bad_op",
    [
        "C 0.3,0.0,0.2 yaw_free",
        "C d 0,0,0.05 yaw_free",
        "C d 0,0,0.05 down90:yaw_free",
        "C @p+0,0,0.02 down45:orbit",
        "C a 0,0,0.02 q=0,1,0,0:orbit",
        "C 0.3,0.0,0.2 q=0,1,0,0:yaw_free",
        "T 0.3,0.0,0.2 orbit",
        "T 0.3,0.0,0.2 keep:yaw_free",
        "T 0.3,0.0,0.2 keep:orbit",
        "T 0.3,0.0,0.2 down30:unknown",
        "T 0.3,0.0,0.2 down30:yaw_free:orbit",
        "T 0.3,0.0,0.2 :yaw_free",
    ],
)
def test_contact_moves_and_malformed_freedom_tokens_rejected(bad_op):
    with pytest.raises(ProtocolRepairError) as exc:
        compile_dsl(
            _packet(bad_op),
            frame_id=1,
            views={},
            active_anchors={"p": {"frame_id": 1}},
        )
    assert exc.value.evidence["no_candidate_executed"] is True


def test_optional_seg_appearance_query_decoupled_from_obj():
    raw = _packet(
        "T 0.45,-0.21,0.26 down45:yaw_free obj=side_mug seg=white_ceramic_mug @obs",
        "T 0.40,0.10,0.28 yaw_free seg=white ceramic mug with handle obj=side_mug @held",
        "C d 0,0,0.05 obj=side_mug @rel seg=tipped ceramic mug",
        "C d 0,0,-0.02 obj=side_mug",
    )
    answer, batch = compile_batch(raw, frame_id=4, views={})
    s0, s1, s2, s3 = batch.actions
    assert s0.object == "side_mug" and s0.appearance_query == "white_ceramic_mug" and s0.checkpoint == "observe"
    assert s1.object == "side_mug" and s1.appearance_query == "white ceramic mug with handle" and s1.checkpoint == "held"
    assert s2.object == "side_mug" and s2.appearance_query == "tipped ceramic mug" and s2.checkpoint == "released"
    assert s3.object == "side_mug" and s3.appearance_query is None

    assert s0.command()["appearance_query"] == "white_ceramic_mug"
    assert s1.command()["appearance_query"] == "white ceramic mug with handle"
    assert "appearance_query" not in s3.command()

    suspended = suspend(batch.actions)
    assert suspended[0]["appearance_query"] == "white_ceramic_mug"
    assert "appearance_query" not in suspended[3]
    json.dumps(answer, allow_nan=False)
    json.dumps(suspended, allow_nan=False)


@pytest.mark.parametrize(
    "bad_seg_op",
    [
        "T 0.2,0.1,0.3 obj=mug seg=",
        "T 0.2,0.1,0.3 obj=mug seg=   @obs",
        "T 0.2,0.1,0.3 obj=mug seg=first seg=second",
        "T 0.2,0.1,0.3 seg=first | T 0.2,0.1,0.35 obj=mug",
        "T 0.2,0.1,0.3 obj=mug seg=__reserved",
    ],
)
def test_invalid_seg_suffix_rejected(bad_seg_op):
    with pytest.raises(ProtocolRepairError) as exc:
        compile_dsl(_packet(bad_seg_op), frame_id=1, views={})
    assert exc.value.evidence["no_candidate_executed"] is True


def test_control_threads_active_goal_freedoms_and_appearance_query_to_motion():
    _, batch = compile_batch(
        _packet("T 0.30,0.0,0.25 down45:orbit | T 0.32,0.0,0.25 yaw_free obj=mug seg=white ceramic mug"),
        frame_id=0,
        views={},
    )
    segment = dict(batch.segments[0], _candidate_indices=[0, 1])
    captured = {}

    rb = NS(
        steps=0,
        step_phase=None,
        step_candidate_index=None,
        eef_pose=lambda: (np.eye(3), np.array([0.25, 0.0, 0.25])),
    )

    def fake_transit(goals, obj_name, **kwargs):
        captured["freedoms"] = dict(motion._active_goal_freedoms)
        captured["appearance_query"] = motion._active_appearance_query
        captured["obj_name"] = obj_name
        rb.step_candidate_index = goals[0][0]
        return True, "arrived", {}

    motion = NS(
        rb=rb,
        h=NS(),
        bridge=NS(site_rotation=quat_wxyz_to_mat),
        _transit=fake_transit,
        interrupts=(),
    )
    result = execute_group(motion, segment)
    assert result["ok"] is True
    assert captured["obj_name"] == "mug"
    assert captured["appearance_query"] == "white ceramic mug"
    assert set(captured["freedoms"]) == {0, 1}
    assert captured["freedoms"][0].mode == "orbit"
    assert captured["freedoms"][1].mode == "yaw_free"
    # Cleared in finally block after segment execution completes.
    assert motion._active_goal_freedoms == {}
    assert motion._active_appearance_query is None
