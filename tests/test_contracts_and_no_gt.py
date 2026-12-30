"""Verify shared cross-block contracts and strict zero-GT sensor-only boundaries."""
import ast
from pathlib import Path

from reham.agent.policy import DEFAULT_POLICY
from reham.contracts import (
    InertialLoadState,
    OrientationFreedom,
    PartGeometry,
    StopDiagnostic,
)


def test_default_policy_enforces_checkpoint_handoff():
    assert DEFAULT_POLICY.local_control == "shadow"


def test_contracts_roundtrip_and_scaling():
    freedom = OrientationFreedom(mode="yaw_free", yaw_half_range_rad=1.5708)
    assert freedom.mode == "yaw_free"
    part = PartGeometry(
        views_fused=("external_left", "external_right", "wrist"),
        sample_count=128,
        principal_yaw_rad=0.52,
        recommended_jaw_down_yaw_deg=30.0,
        observed_spans_m=(0.12, 0.052),
        jaw_graspable_width_m=0.052,
        top_z_m=0.182,
        local_support_z_m=0.050,
        height_above_support_m=0.132,
        shadow_occluded_axes=(False, False),
    )
    payload = part.to_dict()
    assert payload["sensor_only_no_gt"] is True
    assert payload["jaw_graspable_width_m"] == 0.052

    load = InertialLoadState(attached=True, estimated_weight_n=9.8, grip_gap_m=0.072, accel_scale=0.45)
    assert 0.55 <= load.vel_scale < 1.0

    diag = StopDiagnostic(
        step=120,
        segment_id="segment_01",
        reason="segment_stall",
        brake_state="stopped",
        stop_speed_rad_s=0.012,
        heavy_end_dir_world=(0.8, 0.6, 0.0),
    )
    assert diag.heavy_end_dir_world == (0.8, 0.6, 0.0)


def test_no_privileged_simulator_gt_in_shared_reham_packages():
    root = Path(__file__).resolve().parents[1] / "src" / "reham"
    forbidden_attrs = {
        "rigid_object",
        "root_pose",
        "root_velocity",
        "bbox_mm",
        "scene_object_poses",
        "object_truth",
        "ground_truth",
        "physical_truth",
        "simulator_contacts",
    }
    for py in root.rglob("*.py"):
        rel = py.relative_to(root).parts
        if rel[0] in ("benchmarks", "offline"):
            continue
        if py.name == "protocol.py":
            continue
        tree = ast.parse(py.read_text(), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, (py, node.lineno, node.attr)
