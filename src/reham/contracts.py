"""Shared cross-block data contracts for ReHAM v3.

Pure standard-library dataclasses (no heavy or circular runtime imports) so that
Block 1 (Grounding & Payload), Block 2 (Receding-Horizon Contract),
Block 3 (Manifold TRACE & Inertial Dynamics), and Block 4 (6D Compliant Contact
& Causal Diagnostics) communicate through explicit, immutable types.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

OrientationMode = Literal["exact", "keep", "down", "yaw_free", "orbit"]


@dataclass(frozen=True)
class OrientationFreedom:
    """Block 2 -> Block 3: Task-level rotational constraint for target pose T_g."""
    mode: OrientationMode = "exact"
    yaw_half_range_rad: float = 0.0          # e.g., pi/2 for yaw_free carry/place
    orbit_half_range_rad: float = 0.0        # e.g., 0.6109 rad (~35 deg) around jaw axis for approach
    upright_tilt_tol_rad: float = 0.1745     # ~10 deg max tilt of grasped up_site from world +Z


@dataclass(frozen=True)
class PartGeometry:
    """Block 1 -> Block 2: Pure-sensor 3-view RGB-D fused surface envelope (zero simulator GT)."""
    views_fused: tuple[str, ...]
    sample_count: int
    principal_yaw_rad: float                 # major axis yaw in (-pi/2, pi/2]
    recommended_jaw_down_yaw_deg: float      # calibrated down<Yaw> aligning jaw axis across minor span
    observed_spans_m: tuple[float, float]    # (major_span_m, minor_span_m) of fused observed points
    jaw_graspable_width_m: float | None      # minor horizontal span if both sides observed, else None
    top_z_m: float                           # 95th-percentile world Z
    local_support_z_m: float | None          # estimated support plane height in surrounding annulus
    height_above_support_m: float | None     # top_z_m - local_support_z_m
    shadow_occluded_axes: tuple[bool, bool]  # True where opposite face lies in unobserved ray shadow

    def to_dict(self) -> dict:
        return {
            "views_fused": list(self.views_fused),
            "sample_count": int(self.sample_count),
            "principal_yaw_rad": round(float(self.principal_yaw_rad), 4),
            "recommended_jaw_down_yaw_deg": round(float(self.recommended_jaw_down_yaw_deg), 1),
            "observed_spans_m": [round(float(x), 4) for x in self.observed_spans_m],
            "jaw_graspable_width_m": (
                None if self.jaw_graspable_width_m is None else round(float(self.jaw_graspable_width_m), 4)
            ),
            "top_z_m": round(float(self.top_z_m), 4),
            "local_support_z_m": (
                None if self.local_support_z_m is None else round(float(self.local_support_z_m), 4)
            ),
            "height_above_support_m": (
                None if self.height_above_support_m is None else round(float(self.height_above_support_m), 4)
            ),
            "shadow_occluded_axes": [bool(x) for x in self.shadow_occluded_axes],
            "sensor_only_no_gt": True,
        }


@dataclass(frozen=True)
class InertialLoadState:
    """Block 4 -> Block 3: Measured static payload force/torque latched during contact lift."""
    attached: bool = False
    estimated_weight_n: float = 0.0          # max(0.0, -delta_Fz_world)
    grip_gap_m: float = 0.0
    thin_hold: bool = False
    tipping_moment_world_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    heavy_end_dir_world: tuple[float, float, float] | None = None
    accel_scale: float = 1.0                 # [0.35, 1.0] dynamic scaling for TRACE time_parameterize

    @property
    def vel_scale(self) -> float:
        return float(max(0.55, self.accel_scale ** 0.5))


@dataclass(frozen=True)
class StopDiagnostic:
    """Block 3/4 -> Block 2: Persistent physical interruption summary preserved across s=meas."""
    step: int
    segment_id: str
    reason: str
    brake_state: str
    stop_speed_rad_s: float
    progress_along_target_m: float | None = None
    force_change_world_n: tuple[float, float, float] | None = None
    torque_change_world_nm: tuple[float, float, float] | None = None
    heavy_end_dir_world: tuple[float, float, float] | None = None
    detail: dict = field(default_factory=dict)
